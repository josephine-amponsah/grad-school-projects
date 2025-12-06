#!/usr/bin/env python3
"""
Robustify ELECTRA-small on MultiNLI using Forgettable Examples

This script implements the approach from "Increasing Robustness to Spurious Correlations
using Forgettable Examples" (Toneva et al., 2019).

The strategy:
1. Train model on full training data, tracking which examples are "forgettable"
   (learned then forgotten, or never learned during training)
2. Fine-tune again on only the forgettable examples to reduce reliance on spurious correlations

Forgettable examples are those that:
- Are learned at some point but forgotten later (margins decrease during training)
- Or never learned (margins always near 0)

These minority examples help the model generalize better OOD.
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


def compute_confusion(true_labels, pred_labels, num_labels=3):
    cm = np.zeros((num_labels, num_labels), dtype=int)
    for t, p in zip(true_labels, pred_labels):
        cm[int(t), int(p)] += 1
    return cm.tolist()


def track_forgetting_on_dataset(model, dataset, tokenizer, batch_size=32, device='cpu'):
    """
    Track correctness and margins on a dataset to identify forgettable examples.
    Returns: dict of example_id -> list of (margin, correct) tuples
    """
    model.eval()
    example_stats = defaultdict(list)
    
    # Use HuggingFace dataset torch format so DataLoader yields tensors directly
    ds_torch = dataset.with_format('torch')
    dataloader = DataLoader(ds_torch, batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for batch in dataloader:
            # Extract example_id and labels before moving to device
            example_ids = batch.pop('example_id', None)
            # Accept either 'labels' (HF default) or 'label' (some datasets)
            labels = batch.pop('labels', None)
            if labels is None and 'label' in batch:
                labels = batch.pop('label', None)

            # Move remaining tensors to device
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}

            # Call model without passing any unexpected keys (we removed label/labels above)
            outputs = model(**batch)
            logits = outputs.logits
            
            if labels is not None and example_ids is not None:
                labels = labels.to(device)
                # Compute margins: logit of correct class - max of other classes
                correct_logits = logits[range(len(labels)), labels]
                other_logits = logits.clone()
                other_logits[range(len(labels)), labels] = float('-inf')
                max_other = other_logits.max(dim=1)[0]
                margins = correct_logits - max_other
                
                # Track per example
                for i, (ex_id, margin, label) in enumerate(zip(example_ids, margins, labels)):
                    ex_id_val = int(ex_id)
                    pred_label = logits[i].argmax().item()
                    correct = (pred_label == label.item())
                    example_stats[ex_id_val].append((float(margin), correct))
    
    model.train()
    return example_stats


def identify_forgettable_examples_from_stats(example_stats, threshold=0.1):
    """
    Identify forgettable examples using percentile-based thresholding.
    
    Instead of a fixed margin threshold, we select the bottom X% of examples
    by average margin. This ensures we focus on genuinely uncertain examples.
    
    Returns: set of forgettable example indices
    """
    forgettable = set()
    
    # Collect all margins to compute percentile
    all_margins = []
    example_margin_map = {}
    
    for ex_id, stats_list in example_stats.items():
        if not stats_list:
            continue
        
        margins, correctness = zip(*stats_list)
        avg_margin = float(np.mean(margins))
        all_margins.append(avg_margin)
        example_margin_map[ex_id] = avg_margin
    
    if not all_margins:
        return forgettable
    
    # Use percentile-based threshold: bottom 20% by margin
    # threshold param now controls percentile (default 0.2 = 20th percentile)
    margin_threshold = np.percentile(all_margins, threshold * 100)
    
    print(f'Margin threshold (percentile {threshold*100:.0f}): {margin_threshold:.4f}')
    print(f'Margin stats: min={min(all_margins):.4f}, max={max(all_margins):.4f}, mean={np.mean(all_margins):.4f}')
    
    for ex_id, avg_margin in example_margin_map.items():
        if avg_margin < margin_threshold:
            forgettable.add(ex_id)
    return forgettable


def prepare_dataset_hypothesis_only(examples, tokenizer, max_seq_length=None):
    """
    Tokenize only the hypothesis text for hypothesis-only experiments.

    `examples` is a batch dict (lists). Returns a tokenized examples dict compatible
    with the Trainer (input_ids, attention_mask, token_type_ids where applicable).
    """
    max_seq_length = tokenizer.model_max_length if max_seq_length is None else max_seq_length

    # Support multiple possible field names
    if 'hypothesis' in examples:
        hypotheses = examples['hypothesis']
    elif 'sentence2' in examples:
        hypotheses = examples['sentence2']
    else:
        # Attempt to find a key that looks like hypothesis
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

    # No label handling here; caller will attach 'label' if present
    return tokenized


def main():
    parser = argparse.ArgumentParser(
        description='Robustify ELECTRA-small using forgettable examples'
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
                        help='Epochs for phase 2 (forgettable examples)')
    parser.add_argument('--learning_rate', type=float, default=2e-5)
    parser.add_argument('--learning_rate_phase2', type=float, default=None,
                        help='Learning rate for phase 2 (default: 0.5x phase 1 LR)')
    parser.add_argument('--forgettable_percentile', type=float, default=0.2,
                        help='Percentile of examples to use as forgettable (default: 0.2 = bottom 20%)')
    parser.add_argument('--output_dir', type=str, default='robustified_electra')
    parser.add_argument('--hypothesis_only', action='store_true',
                        help='If set, train/evaluate using only the hypothesis text (no premise)')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    # Set Phase 2 learning rate if not provided
    if args.learning_rate_phase2 is None:
        args.learning_rate_phase2 = args.learning_rate * 0.5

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

    # Load model and tokenizer
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=3)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    os.makedirs(args.output_dir, exist_ok=True)

    # Define label normalization functions once, reuse across phases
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

    # ===== PHASE 1: Train on full dataset while tracking forgettable examples =====
    print('\n' + '='*80)
    print('PHASE 1: Training on full dataset (tracking forgettable examples)')
    print('='*80)

    if 'train' in dataset:
        train_split = dataset['train']
        if args.max_train_samples:
            train_split = train_split.select(range(min(len(train_split), args.max_train_samples)))
        
        print(f'Preparing training set ({len(train_split)} examples)')
        
        train_split = train_split.map(ensure_label)
        filtered_train = train_split.filter(lambda ex: ex['label'] != -1)
        print(f'Filtered training set: {len(filtered_train)} / {len(train_split)} examples')
        
        # Add example IDs BEFORE any further processing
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

        # Phase 1 training with forgetting tracking
        training_args = TrainingArguments(
            output_dir=os.path.join(args.output_dir, 'phase1'),
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            num_train_epochs=args.num_epochs_phase1,
            learning_rate=args.learning_rate,
            seed=args.seed,
            do_train=True,
            do_eval=False,
            save_strategy='no',
            logging_steps=100,
            remove_unused_columns=False,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_featurized,
            tokenizer=tokenizer,
        )

        print('Starting Phase 1 training (will track forgetting after training)...')
        trainer.train()
        print('Phase 1 training complete!')

        # Track forgettable examples after training
        print('Tracking forgettable examples...')
        example_stats = track_forgetting_on_dataset(
            model,
            train_featurized,
            tokenizer,
            batch_size=args.batch_size,
            device=model.device
        )

        # Identify forgettable examples using percentile-based threshold
        forgettable_ids = identify_forgettable_examples_from_stats(
            example_stats,
            threshold=args.forgettable_percentile
        )
        print(f'\nIdentified {len(forgettable_ids)} forgettable examples out of {len(filtered_train)}')
        print(f'Forgettable ratio: {100*len(forgettable_ids)/len(filtered_train):.1f}%')

        # Safety check
        if len(forgettable_ids) > len(filtered_train) * 0.5:
            print(f"⚠️  WARNING: >50% marked forgettable. Percentile threshold may be too high.")
            print(f"Consider lowering --forgettable_percentile (currently {args.forgettable_percentile})")

        # ===== PHASE 2: Fine-tune on forgettable examples only =====
        print('\n' + '='*80)
        print('PHASE 2: Fine-tuning on forgettable examples only')
        print('='*80)

        # Filter to forgettable examples
        forgettable_train = filtered_train.filter(
            lambda ex: ex['example_id'] in forgettable_ids
        )
        print(f'Filtered to {len(forgettable_train)} forgettable examples')

        # Re-tokenize forgettable subset
        forgettable_featurized = forgettable_train.map(
            prepare_fn,
            batched=True,
            remove_columns=[c for c in forgettable_train.column_names if c not in ['input_ids', 'token_type_ids', 'attention_mask', 'label', 'example_id']]
        )

        # Phase 2 training arguments with reduced overfitting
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
            weight_decay=0.01,  # Add L2 regularization
            warmup_ratio=0.1,   # Warmup helps stability
            remove_unused_columns=False,
        )

        trainer_phase2 = Trainer(
            model=model,
            args=training_args_phase2,
            train_dataset=forgettable_featurized,
            tokenizer=tokenizer,
        )

        print('Starting Phase 2 training (on forgettable examples)...')
        print(f'  Learning rate: {args.learning_rate_phase2}')
        print(f'  Epochs: {args.num_epochs_phase2}')
        print(f'  Weight decay: 0.01')
        trainer_phase2.train()
        print('Phase 2 training complete!')

        # Save robustified model
        model_save_path = os.path.join(args.output_dir, 'robustified_model')
        model.save_pretrained(model_save_path)
        tokenizer.save_pretrained(model_save_path)
        print(f'Robustified model saved to {model_save_path}')

        # Save forgettable example info
        forgettable_info = {
            'num_forgettable': len(forgettable_ids),
            'num_total_training': len(filtered_train),
            'forgettable_ratio': len(forgettable_ids) / len(filtered_train),
            'forgettable_percentile': args.forgettable_percentile,
            'forgettable_example_ids': sorted(list(forgettable_ids))[:1000]  # Save first 1000 for reference
        }
        with open(os.path.join(args.output_dir, 'forgettable_info.json'), 'w') as f:
            json.dump(forgettable_info, f, indent=2)
        print(f'Forgettable example info saved')

    else:
        print('WARNING: No training split found in dataset')

    # ===== EVALUATION: Test robustified model on dev sets =====
    print('\n' + '='*80)
    print('EVALUATION: Testing robustified model on dev sets')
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
        print('->', results)

        # Save metrics
        metrics_path = os.path.join(args.output_dir, f'metrics_{short_name}.json')
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)

        all_results[short_name] = {'metrics': results}

    # Summary
    summary_path = os.path.join(args.output_dir, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2)

    print(f'\nDone. Results written to {args.output_dir}')


if __name__ == '__main__':
    main()