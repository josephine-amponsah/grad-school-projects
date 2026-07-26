#!/usr/bin/env python3
"""
Robustify ELECTRA-small on MultiNLI using Dataset Cartography

Dataset Cartography (Swayamdipta et al., 2020) maps training dynamics to identify:
- Ambiguous examples: high variability, low confidence
- Hard-to-learn: low confidence, low variability
- Easy-to-learn: high confidence, low variability

Strategy:
1. Train on full data, track per-example confidence at each checkpoint
2. Compute cartography metrics (confidence, variability) for each example
3. Fine-tune on hard + ambiguous examples to focus on difficult cases
"""
import os
import json
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np

import datasets
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

from helpers import prepare_dataset_nli, compute_accuracy


def find_multinli_dir(provided_dir=None):
    candidates = []
    if provided_dir:
        candidates.append(provided_dir)
    candidates.append(os.path.join(os.getcwd(), 'multinli_1.0'))
    candidates.append(os.path.expanduser('~/Downloads/multinli_1.0'))
    candidates.append('/Users/josephine-school/Downloads/multinli_1.0')

    for c in candidates:
        if not c:
            continue
        if os.path.isdir(c):
            if any(fn for fn in os.listdir(c) if fn.startswith('multinli_1.0') and fn.endswith('.jsonl')):
                return c
    return None


def load_multinli(dataset_dir: str):
    files = {}
    mapping = {
        'train': 'multinli_1.0_train.jsonl',
        'dev_matched': 'multinli_1.0_dev_matched.jsonl',
        'dev_mismatched': 'multinli_1.0_dev_mismatched.jsonl'
    }
    for split, name in mapping.items():
        p = os.path.join(dataset_dir, name)
        if os.path.exists(p):
            files[split] = p

    if not files:
        raise FileNotFoundError(f'No MultiNLI jsonl files found in {dataset_dir}')

    return datasets.load_dataset('json', data_files=files)


def track_training_dynamics(model, dataset, tokenizer, batch_size=32, device='cpu'):
    """
    Track per-example confidence during evaluation.
    Returns: dict of example_idx -> confidence (probability of correct class)
    """
    model.eval()
    confidences = {}
    
    ds_torch = dataset.with_format('torch')
    dataloader = DataLoader(ds_torch, batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        example_idx = 0
        for batch in dataloader:
            # Extract and remove example_id before passing to model
            example_ids = batch.pop('example_id', None)
            labels = batch.pop('labels', None)
            if labels is None and 'label' in batch:
                labels = batch.pop('label', None)
            
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            
            outputs = model(**batch)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1)
            
            if labels is not None:
                labels = labels.to(device)
                # Get probability of correct class
                batch_size_actual = len(labels)
                correct_probs = probs[range(batch_size_actual), labels].cpu().numpy()
                
                if example_ids is not None:
                    # Use actual example IDs if available
                    example_ids = example_ids.cpu().numpy()
                    for i, (ex_id, conf) in enumerate(zip(example_ids, correct_probs)):
                        confidences[int(ex_id)] = float(conf)
                else:
                    # Fallback to sequential indexing
                    for i, conf in enumerate(correct_probs):
                        confidences[example_idx] = float(conf)
                        example_idx += 1
    
    model.train()
    return confidences


def compute_cartography_metrics(all_confidences_per_checkpoint):
    """
    Compute cartography metrics from confidence trajectories.
    
    Args:
        all_confidences_per_checkpoint: list of dicts, each dict is {example_idx -> confidence}
    
    Returns:
        dict of example_idx -> {'confidence': float, 'variability': float}
    """
    example_metrics = defaultdict(lambda: {'confidences': []})
    
    # Collect confidences across checkpoints
    for checkpoint_confidences in all_confidences_per_checkpoint:
        for ex_idx, conf in checkpoint_confidences.items():
            example_metrics[ex_idx]['confidences'].append(conf)
    
    # Compute metrics
    cartography = {}
    for ex_idx, data in example_metrics.items():
        confs = np.array(data['confidences'])
        avg_confidence = float(np.mean(confs))
        variability = float(np.std(confs))  # Variability = std dev of confidence across checkpoints
        
        cartography[ex_idx] = {
            'confidence': avg_confidence,
            'variability': variability
        }
    
    return cartography


def categorize_examples(cartography, confidence_threshold=0.5, variability_threshold=0.1):
    """
    Categorize examples into easy, hard, and ambiguous based on cartography metrics.
    
    - Easy-to-learn: high confidence, low variability
    - Hard-to-learn: low confidence, low variability
    - Ambiguous: high variability
    
    Returns:
        dict with 'easy', 'hard', 'ambiguous' sets of example indices
    """
    easy = set()
    hard = set()
    ambiguous = set()
    
    for ex_idx, metrics in cartography.items():
        conf = metrics['confidence']
        var = metrics['variability']
        
        if var >= variability_threshold:
            # High variability = ambiguous
            ambiguous.add(ex_idx)
        elif conf >= confidence_threshold:
            # High confidence, low variability = easy
            easy.add(ex_idx)
        else:
            # Low confidence, low variability = hard
            hard.add(ex_idx)
    
    return {
        'easy': easy,
        'hard': hard,
        'ambiguous': ambiguous
    }


def prepare_dataset_hypothesis_only(examples, tokenizer, max_seq_length=None):
    """Tokenize only hypothesis for hypothesis-only experiments."""
    max_seq_length = tokenizer.model_max_length if max_seq_length is None else max_seq_length

    if 'hypothesis' in examples:
        hypotheses = examples['hypothesis']
    elif 'sentence2' in examples:
        hypotheses = examples['sentence2']
    else:
        possible = None
        for k in examples.keys():
            lk = k.lower()
            if lk.endswith('hypothesis') or lk.endswith('sentence2') or lk == 's2' or lk == 'sent2':
                possible = k
                break
        if possible:
            hypotheses = examples[possible]
        else:
            raise KeyError('Could not find hypothesis field in examples: ' + ",".join(list(examples.keys())))

    tokenized = tokenizer(
        hypotheses,
        truncation=True,
        max_length=max_seq_length,
        padding='max_length'
    )
    return tokenized


def main():
    parser = argparse.ArgumentParser(
        description='Robustify ELECTRA-small using Dataset Cartography'
    )
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Path to MultiNLI dataset directory')
    parser.add_argument('--model', type=str, default='google/electra-small-discriminator',
                        help='Initial model to start from')
    parser.add_argument('--max_length', type=int, default=128)
    parser.add_argument('--max_train_samples', type=int, default=None,
                        help='Limit training samples for quick runs')
    parser.add_argument('--max_eval_samples', type=int, default=None,
                        help='Limit eval samples for quick runs')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_epochs_phase1', type=int, default=2,
                        help='Epochs for phase 1 (full data)')
    parser.add_argument('--num_epochs_phase2', type=int, default=1,
                        help='Epochs for phase 2 (hard + ambiguous examples)')
    parser.add_argument('--learning_rate', type=float, default=2e-5)
    parser.add_argument('--learning_rate_phase2', type=float, default=None,
                        help='Learning rate for phase 2')
    parser.add_argument('--confidence_threshold', type=float, default=0.5,
                        help='Threshold for easy vs hard examples')
    parser.add_argument('--variability_threshold', type=float, default=0.1,
                        help='Threshold for ambiguous examples')
    parser.add_argument('--phase2_subset', type=str, default='hard_ambiguous',
                        choices=['hard_ambiguous', 'hard_only', 'ambiguous_only', 'both'],
                        help='Which examples to fine-tune on in Phase 2')
    parser.add_argument('--hard_ambiguous_ratio', type=float, default=None,
                        help='For phase2_subset="both": ratio of ambiguous examples (0.0-1.0). E.g., 0.7 = 70%% ambiguous, 30%% hard')
    parser.add_argument('--curriculum', action='store_true',
                        help='Use curriculum learning: train on ambiguous first, then hard examples')
    parser.add_argument('--curriculum_ambiguous_epochs', type=int, default=None,
                        help='Epochs for ambiguous examples in curriculum mode (defaults to half of num_epochs_phase2)')
    parser.add_argument('--curriculum_hard_epochs', type=int, default=None,
                        help='Epochs for hard examples in curriculum mode (defaults to half of num_epochs_phase2)')
    parser.add_argument('--output_dir', type=str, default='cartography_electra')
    parser.add_argument('--hypothesis_only', action='store_true',
                        help='Train using only hypothesis (no premise)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    if args.learning_rate_phase2 is None:
        args.learning_rate_phase2 = args.learning_rate

    # Set curriculum defaults
    if args.curriculum:
        if args.curriculum_ambiguous_epochs is None:
            args.curriculum_ambiguous_epochs = max(1, args.num_epochs_phase2 // 2)
        if args.curriculum_hard_epochs is None:
            args.curriculum_hard_epochs = max(1, args.num_epochs_phase2 - args.curriculum_ambiguous_epochs)
        print(f'Curriculum mode: {args.curriculum_ambiguous_epochs} epochs on ambiguous, {args.curriculum_hard_epochs} epochs on hard')
    
    # Validate hard_ambiguous_ratio
    if args.hard_ambiguous_ratio is not None:
        if not 0.0 <= args.hard_ambiguous_ratio <= 1.0:
            raise ValueError(f'--hard_ambiguous_ratio must be between 0.0 and 1.0, got {args.hard_ambiguous_ratio}')
        if args.phase2_subset not in ['hard_ambiguous', 'both']:
            print(f'WARNING: --hard_ambiguous_ratio specified but phase2_subset is {args.phase2_subset}. Ratio will be ignored.')

    # Load dataset
    multinli_dir = find_multinli_dir(args.data_dir)
    if multinli_dir:
        print(f'Loading MultiNLI from {multinli_dir}')
        dataset = load_multinli(multinli_dir)
        splits = []
        if 'dev_matched' in dataset:
            splits.append(('dev_matched', 'matched'))
        if 'dev_mismatched' in dataset:
            splits.append(('dev_mismatched', 'mismatched'))
    else:
        print('MultiNLI files not found locally; falling back to GLUE MNLI')
        dataset = datasets.load_dataset('glue', 'mnli')
        splits = [('validation_matched', 'matched'), ('validation_mismatched', 'mismatched')]

    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=3)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    os.makedirs(args.output_dir, exist_ok=True)

    label_map = {'entailment': 0, 'neutral': 1, 'contradiction': 2}

    def _map_label_val(l):
        if l is None:
            return -1
        if isinstance(l, (int, float)):
            return int(l)
        if isinstance(l, str):
            if l.isdigit():
                return int(l)
            if l == '-':
                return -1
            low = l.strip().lower()
            return label_map.get(low, -1)
        return -1

    def ensure_label(example):
        if 'label' in example:
            raw = example['label']
        elif 'gold_label' in example:
            raw = example['gold_label']
        else:
            raw = None
            for k in example.keys():
                lk = k.lower()
                if lk == 'gold_label' or lk == 'label':
                    raw = example[k]
                    break
        return {'label': _map_label_val(raw)}

    # ===== PHASE 1: Train on full dataset with cartography tracking =====
    print('\n' + '='*80)
    print('PHASE 1: Training on full dataset (tracking with Dataset Cartography)')
    print('='*80)

    if 'train' in dataset:
        train_split = dataset['train']
        if args.max_train_samples:
            train_split = train_split.select(range(min(len(train_split), args.max_train_samples)))
        
        print(f'Preparing training set ({len(train_split)} examples)')
        
        train_split = train_split.map(ensure_label)
        filtered_train = train_split.filter(lambda ex: ex['label'] != -1)
        print(f'Filtered training set: {len(filtered_train)} / {len(train_split)} examples')
        
        # Add example IDs for tracking
        def add_example_id(ex, idx):
            ex['example_id'] = idx
            return ex
        
        filtered_train = filtered_train.map(add_example_id, with_indices=True)
        
        # Tokenize
        if args.hypothesis_only:
            prepare_fn = lambda exs: prepare_dataset_hypothesis_only(exs, tokenizer, max_seq_length=args.max_length)
        else:
            prepare_fn = lambda exs: prepare_dataset_nli(exs, tokenizer, max_seq_length=args.max_length)

        train_featurized = filtered_train.map(
            prepare_fn,
            batched=True,
            remove_columns=[c for c in filtered_train.column_names if c not in ['input_ids', 'token_type_ids', 'attention_mask', 'label', 'example_id']]
        )
        
        # Store mapping and remove example_id before training
        example_id_list = [int(filtered_train[i]['example_id']) for i in range(len(filtered_train))]
        train_featurized = train_featurized.remove_columns(['example_id'])

        # Phase 1 training with cartography tracking
        training_args = TrainingArguments(
            output_dir=os.path.join(args.output_dir, 'phase1'),
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            num_train_epochs=args.num_epochs_phase1,
            learning_rate=args.learning_rate,
            seed=args.seed,
            do_train=True,
            do_eval=False,
            save_strategy='epoch',  # Save at every epoch for cartography tracking
            logging_steps=100,
            remove_unused_columns=False,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_featurized,
            tokenizer=tokenizer,
        )

        print('Starting Phase 1 training...')
        trainer.train()
        print('Phase 1 training complete!')

        # Track dynamics across checkpoints
        print('Computing Dataset Cartography metrics...')
        checkpoint_dir = os.path.join(args.output_dir, 'phase1')
        checkpoints = sorted([d for d in os.listdir(checkpoint_dir) if d.startswith('checkpoint-')])
        
        all_confidences = []
        for checkpoint in checkpoints:
            checkpoint_path = os.path.join(checkpoint_dir, checkpoint)
            print(f'  Evaluating checkpoint: {checkpoint}')
            
            model_ckpt = AutoModelForSequenceClassification.from_pretrained(checkpoint_path, num_labels=3)
            model_ckpt.to(model.device)
            
            # Re-create dataset with example_id for tracking
            train_with_ids = train_featurized.add_column('example_id', example_id_list)
            
            confidences = track_training_dynamics(
                model_ckpt,
                train_with_ids,
                tokenizer,
                batch_size=args.batch_size,
                device=model_ckpt.device
            )
            all_confidences.append(confidences)
        
        # Compute cartography metrics
        cartography = compute_cartography_metrics(all_confidences)
        categories = categorize_examples(
            cartography,
            confidence_threshold=args.confidence_threshold,
            variability_threshold=args.variability_threshold
        )
        
        print(f'\nCartography Results:')
        print(f'  Easy-to-learn: {len(categories["easy"])} ({100*len(categories["easy"])/len(filtered_train):.1f}%)')
        print(f'  Hard-to-learn: {len(categories["hard"])} ({100*len(categories["hard"])/len(filtered_train):.1f}%)')
        print(f'  Ambiguous: {len(categories["ambiguous"])} ({100*len(categories["ambiguous"])/len(filtered_train):.1f}%)')
        
        # Save cartography info
        cartography_info = {
            'easy_count': len(categories['easy']),
            'hard_count': len(categories['hard']),
            'ambiguous_count': len(categories['ambiguous']),
            'easy_indices': sorted(list(categories['easy']))[:1000],
            'hard_indices': sorted(list(categories['hard']))[:1000],
            'ambiguous_indices': sorted(list(categories['ambiguous']))[:1000],
            'thresholds': {
                'confidence': args.confidence_threshold,
                'variability': args.variability_threshold
            }
        }
        with open(os.path.join(args.output_dir, 'cartography_info.json'), 'w') as f:
            json.dump(cartography_info, f, indent=2)

        # ===== PHASE 2: Fine-tune on selected examples =====
        print('\n' + '='*80)
        print(f'PHASE 2: Fine-tuning on {args.phase2_subset} examples')
        print('='*80)

        # Normalize 'both' to 'hard_ambiguous' for backward compatibility
        phase2_subset = 'hard_ambiguous' if args.phase2_subset == 'both' else args.phase2_subset

        if phase2_subset == 'hard_ambiguous':
            hard_ids = categories['hard']
            ambiguous_ids = categories['ambiguous']
            
            # Apply ratio if specified
            if args.hard_ambiguous_ratio is not None:
                ratio = args.hard_ambiguous_ratio
                num_ambiguous = len(ambiguous_ids)
                num_hard = len(hard_ids)
                
                # Calculate target counts based on ratio
                # ratio = ambiguous / (ambiguous + hard)
                # We want: final_ambiguous / (final_ambiguous + final_hard) = ratio
                # Keep the larger set intact and sample from the other
                total_target = min(num_ambiguous + num_hard, 
                                  max(num_ambiguous, num_hard) * 2)  # Reasonable upper bound
                
                target_ambiguous = int(total_target * ratio)
                target_hard = total_target - target_ambiguous
                
                # Sample if needed
                if target_ambiguous < num_ambiguous:
                    ambiguous_ids = set(np.random.choice(list(ambiguous_ids), 
                                                         size=target_ambiguous, 
                                                         replace=False))
                if target_hard < num_hard:
                    hard_ids = set(np.random.choice(list(hard_ids), 
                                                    size=target_hard, 
                                                    replace=False))
                
                print(f'Applied ratio {ratio:.2f}: {len(ambiguous_ids)} ambiguous, {len(hard_ids)} hard')
            
            selected_ids = hard_ids | ambiguous_ids
            print(f'Fine-tuning on hard + ambiguous: {len(selected_ids)} examples')
            print(f'  Hard: {len(hard_ids)} ({100*len(hard_ids)/len(selected_ids):.1f}%)')
            print(f'  Ambiguous: {len(ambiguous_ids)} ({100*len(ambiguous_ids)/len(selected_ids):.1f}%)')
            
        elif phase2_subset == 'hard_only':
            selected_ids = categories['hard']
            print(f'Fine-tuning on hard-to-learn only: {len(selected_ids)} examples')
        elif phase2_subset == 'ambiguous_only':
            selected_ids = categories['ambiguous']
            print(f'Fine-tuning on ambiguous only: {len(selected_ids)} examples')
        
        # Filter to selected examples
        selected_train = filtered_train.filter(
            lambda ex: int(ex['example_id']) in selected_ids
        )
        print(f'Filtered to {len(selected_train)} examples')

        # Re-tokenize
        selected_featurized = selected_train.map(
            prepare_fn,
            batched=True,
            remove_columns=[c for c in selected_train.column_names if c not in ['input_ids', 'token_type_ids', 'attention_mask', 'label']]
        )

        # ===== CURRICULUM LEARNING MODE =====
        if args.curriculum and phase2_subset == 'hard_ambiguous':
            print('\n' + '-'*80)
            print('CURRICULUM LEARNING: Stage 1 - Ambiguous examples')
            print('-'*80)
            
            # Filter to ambiguous examples only
            ambiguous_train = filtered_train.filter(
                lambda ex: int(ex['example_id']) in ambiguous_ids
            )
            ambiguous_featurized = ambiguous_train.map(
                prepare_fn,
                batched=True,
                remove_columns=[c for c in ambiguous_train.column_names if c not in ['input_ids', 'token_type_ids', 'attention_mask', 'label']]
            )
            
            print(f'Training on {len(ambiguous_featurized)} ambiguous examples for {args.curriculum_ambiguous_epochs} epochs')
            
            training_args_curriculum_1 = TrainingArguments(
                output_dir=os.path.join(args.output_dir, 'phase2_curriculum_ambiguous'),
                per_device_train_batch_size=args.batch_size,
                per_device_eval_batch_size=args.batch_size,
                num_train_epochs=args.curriculum_ambiguous_epochs,
                learning_rate=args.learning_rate_phase2,
                seed=args.seed,
                do_train=True,
                do_eval=False,
                save_strategy='no',
                logging_steps=100,
                weight_decay=0.01,
                warmup_ratio=0.1,
                remove_unused_columns=False,
            )
            
            trainer_curriculum_1 = Trainer(
                model=model,
                args=training_args_curriculum_1,
                train_dataset=ambiguous_featurized,
                tokenizer=tokenizer,
            )
            
            print(f'  Learning rate: {args.learning_rate_phase2}')
            trainer_curriculum_1.train()
            print('Curriculum Stage 1 complete!')
            
            # ===== Stage 2: Hard examples =====
            print('\n' + '-'*80)
            print('CURRICULUM LEARNING: Stage 2 - Hard examples')
            print('-'*80)
            
            hard_train = filtered_train.filter(
                lambda ex: int(ex['example_id']) in hard_ids
            )
            hard_featurized = hard_train.map(
                prepare_fn,
                batched=True,
                remove_columns=[c for c in hard_train.column_names if c not in ['input_ids', 'token_type_ids', 'attention_mask', 'label']]
            )
            
            print(f'Training on {len(hard_featurized)} hard examples for {args.curriculum_hard_epochs} epochs')
            
            training_args_curriculum_2 = TrainingArguments(
                output_dir=os.path.join(args.output_dir, 'phase2_curriculum_hard'),
                per_device_train_batch_size=args.batch_size,
                per_device_eval_batch_size=args.batch_size,
                num_train_epochs=args.curriculum_hard_epochs,
                learning_rate=args.learning_rate_phase2,
                seed=args.seed,
                do_train=True,
                do_eval=False,
                save_strategy='no',
                logging_steps=100,
                weight_decay=0.01,
                warmup_ratio=0.1,
                remove_unused_columns=False,
            )
            
            trainer_curriculum_2 = Trainer(
                model=model,
                args=training_args_curriculum_2,
                train_dataset=hard_featurized,
                tokenizer=tokenizer,
            )
            
            print(f'  Learning rate: {args.learning_rate_phase2}')
            trainer_curriculum_2.train()
            print('Curriculum Stage 2 complete!')
            print('Phase 2 curriculum training complete!')
            
        else:
            # ===== STANDARD PHASE 2 TRAINING =====
            training_args_phase2 = TrainingArguments(
                output_dir=os.path.join(args.output_dir, 'phase2'),
                per_device_train_batch_size=args.batch_size,
                per_device_eval_batch_size=args.batch_size,
                num_train_epochs=args.num_epochs_phase2,
                learning_rate=args.learning_rate_phase2,
                seed=args.seed,
                do_train=True,
                do_eval=False,
                save_strategy='no',
                logging_steps=100,
                weight_decay=0.01,
                warmup_ratio=0.1,
                remove_unused_columns=False,
            )

            trainer_phase2 = Trainer(
                model=model,
                args=training_args_phase2,
                train_dataset=selected_featurized,
                tokenizer=tokenizer,
            )

            print('Starting Phase 2 training...')
            print(f'  Learning rate: {args.learning_rate_phase2}')
            print(f'  Epochs: {args.num_epochs_phase2}')
            trainer_phase2.train()
            print('Phase 2 training complete!')

        # Save model
        model_save_path = os.path.join(args.output_dir, 'cartography_model')
        model.save_pretrained(model_save_path)
        tokenizer.save_pretrained(model_save_path)
        print(f'Cartography-refined model saved to {model_save_path}')

    else:
        print('WARNING: No training split found in dataset')

    # ===== EVALUATION =====
    print('\n' + '='*80)
    print('EVALUATION: Testing cartography-refined model on dev sets')
    print('='*80)

    all_results = {}

    for split_name, short_name in splits:
        print(f'\nEvaluating on {split_name}')
        raw_split = dataset[split_name]
        if args.max_eval_samples:
            raw_split = raw_split.select(range(min(len(raw_split), args.max_eval_samples)))

        raw_split = raw_split.map(ensure_label)
        raw_split = raw_split.filter(lambda ex: ex['label'] != -1)

        if args.hypothesis_only:
            prepare_fn = lambda exs: prepare_dataset_hypothesis_only(exs, tokenizer, max_seq_length=args.max_length)
        else:
            prepare_fn = lambda exs: prepare_dataset_nli(exs, tokenizer, max_seq_length=args.max_length)
        
        featurized = raw_split.map(
            prepare_fn,
            batched=True,
            remove_columns=raw_split.column_names
        )

        def store_and_return_metrics(eval_preds):
            return compute_accuracy(eval_preds)

        eval_trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=args.output_dir,
                per_device_eval_batch_size=args.batch_size,
                do_eval=True,
            ),
            eval_dataset=featurized,
            tokenizer=tokenizer,
            compute_metrics=store_and_return_metrics
        )

        results = eval_trainer.evaluate()
        
        # Ensure accuracy is computed - sometimes compute_metrics doesn't get called properly
        if 'eval_accuracy' not in results:
            print('Warning: eval_accuracy not in results, computing manually...')
            predictions = eval_trainer.predict(featurized)
            accuracy_metrics = compute_accuracy(predictions)
            results.update(accuracy_metrics)
        
        print('->', results)

        metrics_path = os.path.join(args.output_dir, f'metrics_{short_name}.json')
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)

        all_results[short_name] = {'metrics': results}

    summary_path = os.path.join(args.output_dir, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2)

    print(f'\nDone. Results written to {args.output_dir}')


if __name__ == '__main__':
    main()