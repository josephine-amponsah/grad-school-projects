#!/usr/bin/env python3
"""Fine-tune ELECTRA-small on MultiNLI train set, then evaluate on dev sets and save metrics/predictions.

This script imports helper preprocessing functions from `helpers.py` in this repo.
It will look for a local MultiNLI jsonl dataset directory by default and fall back
to the GLUE MNLI dataset if not found.

Training phase: fine-tunes model on the train split for num_epochs.
Evaluation phase: evaluates fine-tuned model on dev_matched and dev_mismatched splits,
saving metrics, predictions (with logits), and confusion matrices per split.
"""
import os
import json
import argparse
from pathlib import Path
import numpy as np

import datasets
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

from helpers import prepare_dataset_nli, compute_accuracy


def find_multinli_dir(provided_dir=None):
    candidates = []
    if provided_dir:
        candidates.append(provided_dir)
    # common locations (project sibling and Downloads)
    candidates.append(os.path.join(os.getcwd(), 'multinli_1.0'))
    candidates.append(os.path.expanduser('~/Downloads/multinli_1.0'))
    candidates.append('/Users/josephine-school/Downloads/multinli_1.0')

    for c in candidates:
        if not c:
            continue
        if os.path.isdir(c):
            # check for expected files
            if any(fn for fn in os.listdir(c) if fn.startswith('multinli_1.0') and fn.endswith('.jsonl')):
                return c
    return None


def load_multinli(dataset_dir: str):
    # Load the jsonl files into named splits if present.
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Path to a folder containing MultiNLI jsonl files (multinli_1.0_*.jsonl)')
    parser.add_argument('--model', type=str, default='google/electra-small-discriminator')
    parser.add_argument('--max_length', type=int, default=128)
    parser.add_argument('--max_train_samples', type=int, default=None,
                        help='Limit number of training samples (for quick runs)')
    parser.add_argument('--max_eval_samples', type=int, default=None,
                        help='Limit number of eval samples (for quick runs)')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size (reduced to 16 for faster training)')
    parser.add_argument('--output_dir', type=str, default='electra_nli_eval')
    parser.add_argument('--num_epochs', type=int, default=2,
                        help='Number of training epochs (reduced to 2 for quick runs)')
    parser.add_argument('--learning_rate', type=float, default=2e-5,
                        help='Learning rate for fine-tuning')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    args = parser.parse_args()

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
        print('MultiNLI files not found locally; falling back to GLUE MNLI from the hub')
        dataset = datasets.load_dataset('glue', 'mnli')
        splits = [('validation_matched', 'matched'), ('validation_mismatched', 'mismatched')]

    # Load model and tokenizer
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=3)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)

    # Prepare mapping function
    prepare_fn = lambda exs: prepare_dataset_nli(exs, tokenizer, max_seq_length=args.max_length)

    os.makedirs(args.output_dir, exist_ok=True)

    # ===== TRAINING PHASE =====
    print('\n' + '='*80)
    print('TRAINING PHASE: Fine-tuning ELECTRA-small on MultiNLI train set')
    print('='*80)
    
    if 'train' in dataset:
        train_split = dataset['train']
        if args.max_train_samples:
            train_split = train_split.select(range(min(len(train_split), args.max_train_samples)))
        
        print(f'Preparing training set ({len(train_split)} examples)')
        
        # Normalize labels for training set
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

        # Map and filter labels
        train_split = train_split.map(ensure_label)
        filtered_train = train_split.filter(lambda ex: ex['label'] != -1)
        print(f'Filtered training set: {len(filtered_train)} / {len(train_split)} examples after removing unlabeled')
        
        # Tokenize training set
        train_featurized = filtered_train.map(
            prepare_fn,
            batched=True,
            remove_columns=filtered_train.column_names
        )

        # Configure training arguments
        training_args = TrainingArguments(
            output_dir=args.output_dir,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            num_train_epochs=args.num_epochs,
            learning_rate=args.learning_rate,
            seed=args.seed,
            do_train=True,
            do_eval=False,
            save_strategy='no',
            logging_steps=100,
            remove_unused_columns=True,
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_featurized,
            tokenizer=tokenizer,
        )

        print('Starting training...')
        trainer.train()
        print('Training complete!')
        
        # Save trained model
        model_save_path = os.path.join(args.output_dir, 'trained_model')
        model.save_pretrained(model_save_path)
        tokenizer.save_pretrained(model_save_path)
        print(f'Trained model saved to {model_save_path}')
    else:
        print('WARNING: No training split found in dataset. Skipping training phase.')
        training_args = TrainingArguments(
            output_dir=args.output_dir,
            per_device_eval_batch_size=args.batch_size,
            do_train=False,
            do_eval=True,
        )

    # ===== EVALUATION PHASE =====
    print('\n' + '='*80)
    print('EVALUATION PHASE: Evaluating on dev sets')
    print('='*80)

    # Holder for results across splits
    all_results = {}

    for split_name, short_name in splits:
        print(f'\nPreparing split: {split_name}')
        raw_split = dataset[split_name]
        if args.max_eval_samples:
            raw_split = raw_split.select(range(min(len(raw_split), args.max_eval_samples)))

        # Normalize label fields: datasets may use 'label' or 'gold_label' or textual labels like
        # 'entailment'/'neutral'/'contradiction'. We map those to integers {entailment:0, neutral:1, contradiction:2}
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
            # Try common keys
            if 'label' in example:
                raw = example['label']
            elif 'gold_label' in example:
                raw = example['gold_label']
            else:
                # fallback: try to find keys containing 'label' or typical sentence keys
                raw = None
                for k in example.keys():
                    lk = k.lower()
                    if lk == 'gold_label' or lk == 'label':
                        raw = example[k]
                        break
            return {'label': _map_label_val(raw)}

        # Map labels (batched mapping is fine and fast)
        raw_split = raw_split.map(ensure_label)

        # Filter out unlabeled examples (mapped to -1) to avoid evaluation issues
        raw_split = raw_split.filter(lambda ex: ex['label'] != -1)

        featurized = raw_split.map(
            prepare_fn,
            batched=True,
            remove_columns=raw_split.column_names
        )

        # Setup trainer for this evaluation
        eval_predictions = None
        def store_and_return_metrics(eval_preds):
            nonlocal eval_predictions
            eval_predictions = eval_preds
            return compute_accuracy(eval_preds)

        trainer = Trainer(
            model=model,
            args=training_args,
            eval_dataset=featurized,
            tokenizer=tokenizer,
            compute_metrics=store_and_return_metrics
        )

        print(f'Evaluating on {split_name} ({len(raw_split)} examples)')
        results = trainer.evaluate()
        print('->', results)

        # Save metrics
        metrics_path = os.path.join(args.output_dir, f'metrics_{short_name}.json')
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)

        # Save predictions: include predicted scores and predicted label per example
        preds = eval_predictions.predictions if eval_predictions is not None else None
        pred_path = os.path.join(args.output_dir, f'predictions_{short_name}.jsonl')
        if preds is not None:
            with open(pred_path, 'w', encoding='utf-8') as f:
                for i, ex in enumerate(raw_split):
                    scores = preds[i].tolist()
                    pred_label = int(np.argmax(scores))
                    out = dict(ex)
                    out['predicted_scores'] = scores
                    out['predicted_label'] = pred_label
                    f.write(json.dumps(out) + '\n')

            # Compute confusion matrix
            true_labels = [int(x['label']) for x in raw_split]
            pred_labels = [int(np.argmax(p)) for p in preds]
            cm = compute_confusion(true_labels, pred_labels, num_labels=3)
            all_results[short_name] = {'metrics': results, 'confusion_matrix': cm}
        else:
            all_results[short_name] = {'metrics': results}

    # Write a summary file
    summary_path = os.path.join(args.output_dir, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2)

    print(f'Done. Results and predictions written to {args.output_dir}')


if __name__ == '__main__':
    main()
