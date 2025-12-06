#!/usr/bin/env python3
"""
Robustify ELECTRA-small on MultiNLI using Ensemble Debiasing

Ensemble debiasing (Clark et al., 2019; He et al., 2019) works by:
1. Train a weak "artifact expert" model on limited info (e.g., hypothesis-only for NLI)
2. Train main model to predict the RESIDUAL: true_label - artifact_expert_prediction
3. At inference: main_model_pred + artifact_expert_pred

This forces the main model to learn what the artifact model can't, reducing reliance on shortcuts.
"""
import os
import json
import argparse
from collections import defaultdict
import numpy as np

import datasets
import torch
import torch.nn.functional as F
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


def prepare_dataset_hypothesis_only(examples, tokenizer, max_seq_length=None):
    """Tokenize only hypothesis for artifact expert."""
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


def compute_artifact_expert_logits(artifact_expert, dataset, tokenizer, batch_size=32, device='cpu'):
    """
    Get artifact expert predictions on the dataset.
    Returns: dict of example_idx -> logits (3D vector)
    """
    artifact_expert.eval()
    logits_dict = {}
    
    ds_torch = dataset.with_format('torch')
    dataloader = DataLoader(ds_torch, batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        example_idx = 0
        for batch in dataloader:
            # Remove labels and example_id
            batch.pop('labels', None)
            batch.pop('label', None)
            batch.pop('example_id', None)
            
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                     for k, v in batch.items()}
            
            outputs = artifact_expert(**batch)
            logits = outputs.logits.cpu().numpy()
            
            for i, logit_vec in enumerate(logits):
                logits_dict[example_idx] = logit_vec
                example_idx += 1
    
    artifact_expert.train()
    return logits_dict


class ResidualDataset(torch.utils.data.Dataset):
    """
    Custom dataset that computes residual targets on-the-fly.
    target = true_label - artifact_expert_logits
    """
    def __init__(self, base_dataset, artifact_expert_logits):
        self.base_dataset = base_dataset
        self.artifact_expert_logits = artifact_expert_logits
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        item = self.base_dataset[idx]
        
        # Get true label
        label = item.get('labels', item.get('label', -1))
        
        # Get artifact expert logits for this example
        expert_logits = self.artifact_expert_logits.get(idx, np.zeros(3))
        
        # Compute residual target
        # We'll use the difference between one-hot true label and expert prediction
        true_logits = np.zeros(3)
        true_logits[int(label)] = 1.0
        residual_target = true_logits - F.softmax(torch.tensor(expert_logits), dim=0).numpy()
        
        item['residual_target'] = residual_target
        item['labels'] = int(label)
        
        return item
    
    def __setitem__(self, key, value):
        # Dummy implementation for HF compatibility
        pass


class ResidualTrainer(Trainer):
    """Custom trainer that predicts residuals instead of labels directly."""
    
    def __init__(self, artifact_expert_logits=None, **kwargs):
        super().__init__(**kwargs)
        self.artifact_expert_logits = artifact_expert_logits or {}
    
    def compute_loss(self, model, inputs, num_items_in_batch=None, return_outputs=False):
        """Compute residual loss instead of standard classification loss."""
        labels = inputs.pop('labels', None)
        residual_target = inputs.pop('residual_target', None)
        
        outputs = model(**inputs)
        logits = outputs.logits
        
        if residual_target is not None and labels is not None:
            # Compute residual loss
            residual_target = torch.tensor(residual_target, dtype=torch.float32, device=logits.device)
            loss = F.mse_loss(F.softmax(logits, dim=1), residual_target)
        else:
            # Fallback to standard cross-entropy
            loss = F.cross_entropy(logits, labels)
        
        return (loss, outputs) if return_outputs else loss


def prepare_residual_dataset(base_dataset, artifact_expert, tokenizer, batch_size=32, device='cpu'):
    """
    Prepare dataset with residual targets computed from artifact expert.
    """
    print('Computing artifact expert logits...')
    artifact_logits = compute_artifact_expert_logits(
        artifact_expert,
        base_dataset,
        tokenizer,
        batch_size=batch_size,
        device=device
    )
    
    # Add residual targets to dataset
    def add_residual(example, idx):
        label = example.get('label', -1)
        expert_logits = artifact_logits.get(idx, np.zeros(3))
        
        true_probs = np.zeros(3)
        true_probs[int(label)] = 1.0
        expert_probs = torch.softmax(torch.tensor(expert_logits), dim=0).numpy()
        residual = true_probs - expert_probs
        
        example['residual_target'] = residual.tolist()
        return example
    
    residual_dataset = base_dataset.map(
        add_residual,
        with_indices=True
    )
    
    return residual_dataset


def main():
    parser = argparse.ArgumentParser(
        description='Robustify ELECTRA-small using Ensemble Debiasing'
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
    parser.add_argument('--num_epochs_artifact', type=int, default=2,
                        help='Epochs to train artifact expert')
    parser.add_argument('--num_epochs_residual', type=int, default=2,
                        help='Epochs to train residual model')
    parser.add_argument('--learning_rate', type=float, default=2e-5)
    parser.add_argument('--output_dir', type=str, default='ensemble_debiased_electra')
    parser.add_argument('--hypothesis_only', action='store_true',
                        help='Train residual model using only hypothesis (no premise). Artifact expert is always hypothesis-only.')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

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

    # ===== STAGE 1: Train artifact expert (hypothesis-only) =====
    print('\n' + '='*80)
    print('STAGE 1: Training artifact expert (hypothesis-only baseline)')
    print('='*80)

    if 'train' in dataset:
        train_split = dataset['train']
        if args.max_train_samples:
            train_split = train_split.select(range(min(len(train_split), args.max_train_samples)))
        
        print(f'Preparing training set ({len(train_split)} examples)')
        
        train_split = train_split.map(ensure_label)
        filtered_train = train_split.filter(lambda ex: ex['label'] != -1)
        print(f'Filtered training set: {len(filtered_train)} / {len(train_split)} examples')
        
        # Tokenize with hypothesis-only
        print('Tokenizing with hypothesis-only (for artifact expert)...')
        artifact_featurized = filtered_train.map(
            lambda exs: prepare_dataset_hypothesis_only(exs, tokenizer, max_seq_length=args.max_length),
            batched=True,
            remove_columns=[c for c in filtered_train.column_names if c not in ['input_ids', 'token_type_ids', 'attention_mask', 'label']]
        )

        # Train artifact expert
        artifact_expert = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=3)
        
        training_args_artifact = TrainingArguments(
            output_dir=os.path.join(args.output_dir, 'artifact_expert'),
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            num_train_epochs=args.num_epochs_artifact,
            learning_rate=args.learning_rate,
            seed=args.seed,
            do_train=True,
            do_eval=False,
            save_strategy='no',
            logging_steps=100,
            remove_unused_columns=False,
        )

        trainer_artifact = Trainer(
            model=artifact_expert,
            args=training_args_artifact,
            train_dataset=artifact_featurized,
            tokenizer=tokenizer,
        )

        print('Training artifact expert...')
        trainer_artifact.train()
        print('Artifact expert training complete!')

        # Save artifact expert
        artifact_expert_path = os.path.join(args.output_dir, 'artifact_expert_model')
        artifact_expert.save_pretrained(artifact_expert_path)
        tokenizer.save_pretrained(artifact_expert_path)
        print(f'Artifact expert saved to {artifact_expert_path}')

        # ===== STAGE 2: Train residual model =====
        print('\n' + '='*80)
        if args.hypothesis_only:
            print('STAGE 2: Training residual model (hypothesis-only with residual targets)')
        else:
            print('STAGE 2: Training residual model (full NLI with residual targets)')
        print('='*80)

        # Tokenize with full NLI or hypothesis-only based on flag
        if args.hypothesis_only:
            print('Tokenizing with hypothesis-only...')
            residual_featurized = filtered_train.map(
                lambda exs: prepare_dataset_hypothesis_only(exs, tokenizer, max_seq_length=args.max_length),
                batched=True,
                remove_columns=[c for c in filtered_train.column_names if c not in ['input_ids', 'token_type_ids', 'attention_mask', 'label']]
            )
        else:
            print('Tokenizing with full NLI (premise + hypothesis)...')
            residual_featurized = filtered_train.map(
                lambda exs: prepare_dataset_nli(exs, tokenizer, max_seq_length=args.max_length),
                batched=True,
                remove_columns=[c for c in filtered_train.column_names if c not in ['input_ids', 'token_type_ids', 'attention_mask', 'label']]
            )

        # Compute residual targets
        residual_featurized = prepare_residual_dataset(
            residual_featurized,
            artifact_expert,
            tokenizer,
            batch_size=args.batch_size,
            device=artifact_expert.device
        )

        # Train main residual model
        residual_model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=3)

        training_args_residual = TrainingArguments(
            output_dir=os.path.join(args.output_dir, 'residual_model'),
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            num_train_epochs=args.num_epochs_residual,
            learning_rate=args.learning_rate,
            seed=args.seed,
            do_train=True,
            do_eval=False,
            save_strategy='no',
            logging_steps=100,
            remove_unused_columns=False,
        )

        trainer_residual = ResidualTrainer(
            model=residual_model,
            args=training_args_residual,
            train_dataset=residual_featurized,
            tokenizer=tokenizer,
            artifact_expert_logits=None,
        )

        print('Training residual model...')
        trainer_residual.train()
        print('Residual model training complete!')

        # Save residual model
        residual_model_path = os.path.join(args.output_dir, 'residual_model')
        residual_model.save_pretrained(residual_model_path)
        tokenizer.save_pretrained(residual_model_path)
        print(f'Residual model saved to {residual_model_path}')

    else:
        print('WARNING: No training split found in dataset')

    # ===== EVALUATION: Test ensemble on dev sets =====
    print('\n' + '='*80)
    print('EVALUATION: Testing debiased ensemble on dev sets')
    print('='*80)

    artifact_expert = AutoModelForSequenceClassification.from_pretrained(artifact_expert_path, num_labels=3)
    residual_model = AutoModelForSequenceClassification.from_pretrained(residual_model_path, num_labels=3)

    all_results = {}

    for split_name, short_name in splits:
        print(f'\nEvaluating on {split_name}')
        raw_split = dataset[split_name]
        if args.max_eval_samples:
            raw_split = raw_split.select(range(min(len(raw_split), args.max_eval_samples)))

        raw_split = raw_split.map(ensure_label)
        raw_split = raw_split.filter(lambda ex: ex['label'] != -1)

        # Tokenize for both models
        artifact_featurized = raw_split.map(
            lambda exs: prepare_dataset_hypothesis_only(exs, tokenizer, max_seq_length=args.max_length),
            batched=True,
            remove_columns=[c for c in raw_split.column_names if c not in ['input_ids', 'token_type_ids', 'attention_mask', 'label']]
        )

        if args.hypothesis_only:
            # Residual model also uses hypothesis-only
            full_featurized = raw_split.map(
                lambda exs: prepare_dataset_hypothesis_only(exs, tokenizer, max_seq_length=args.max_length),
                batched=True,
                remove_columns=[c for c in raw_split.column_names if c not in ['input_ids', 'token_type_ids', 'attention_mask', 'label']]
            )
        else:
            # Residual model uses full NLI
            full_featurized = raw_split.map(
                lambda exs: prepare_dataset_nli(exs, tokenizer, max_seq_length=args.max_length),
                batched=True,
                remove_columns=[c for c in raw_split.column_names if c not in ['input_ids', 'token_type_ids', 'attention_mask', 'label']]
            )

        # Evaluate artifact expert
        def compute_metrics_artifact(eval_preds):
            return compute_accuracy(eval_preds)

        eval_trainer_artifact = Trainer(
            model=artifact_expert,
            args=TrainingArguments(
                output_dir=args.output_dir,
                per_device_eval_batch_size=args.batch_size,
                do_eval=True,
            ),
            eval_dataset=artifact_featurized,
            tokenizer=tokenizer,
            compute_metrics=compute_metrics_artifact
        )

        artifact_results = eval_trainer_artifact.evaluate()
        print(f'Artifact expert accuracy: {artifact_results}')

        # Evaluate residual model alone
        def compute_metrics_residual(eval_preds):
            return compute_accuracy(eval_preds)

        eval_trainer_residual = Trainer(
            model=residual_model,
            args=TrainingArguments(
                output_dir=args.output_dir,
                per_device_eval_batch_size=args.batch_size,
                do_eval=True,
            ),
            eval_dataset=full_featurized,
            tokenizer=tokenizer,
            compute_metrics=compute_metrics_residual
        )

        residual_results = eval_trainer_residual.evaluate()
        print(f'Residual model accuracy: {residual_results}')

        # Evaluate ensemble (artifact + residual)
        print('Computing ensemble predictions...')
        artifact_expert.eval()
        residual_model.eval()

        ds_torch = full_featurized.with_format('torch')
        dataloader = DataLoader(ds_torch, batch_size=args.batch_size, shuffle=False)

        all_preds = []
        all_labels = []

        with torch.no_grad():
            for batch in dataloader:
                labels = batch.pop('labels', None)
                if labels is None:
                    labels = batch.pop('label', None)

                batch = {k: v.to(residual_model.device) if isinstance(v, torch.Tensor) else v
                         for k, v in batch.items()}

                # Get artifact expert logits (only needs hypothesis, so extract from batch)
                artifact_batch = {k: v for k, v in batch.items() if k in ['input_ids', 'attention_mask', 'token_type_ids']}
                artifact_outputs = artifact_expert(**artifact_batch)
                artifact_logits = artifact_outputs.logits

                # Get residual model logits (full NLI)
                residual_outputs = residual_model(**batch)
                residual_logits = residual_outputs.logits

                # Ensemble: combine predictions
                ensemble_logits = artifact_logits + residual_logits
                preds = ensemble_logits.argmax(dim=1).cpu().numpy()

                all_preds.extend(preds)
                if labels is not None:
                    all_labels.extend(labels.cpu().numpy())

        ensemble_accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
        print(f'Ensemble accuracy: {ensemble_accuracy:.4f}')

        all_results[short_name] = {
            'artifact_expert': artifact_results,
            'residual_model': residual_results,
            'ensemble_accuracy': float(ensemble_accuracy)
        }

    # Summary
    summary_path = os.path.join(args.output_dir, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2)

    print(f'\nDone. Results written to {args.output_dir}')


if __name__ == '__main__':
    main()