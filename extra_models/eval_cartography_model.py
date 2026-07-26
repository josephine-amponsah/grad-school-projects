#!/usr/bin/env python3
"""
Quick script to evaluate a trained cartography model and get accuracy metrics.
"""
import os
import json
import argparse
from pathlib import Path

import datasets
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

from helpers import prepare_dataset_nli, compute_accuracy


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


def main():
    parser = argparse.ArgumentParser(description='Evaluate a cartography model')
    parser.add_argument('--model_dir', type=str, required=True,
                        help='Path to saved model directory')
    parser.add_argument('--hypothesis_only', action='store_true',
                        help='Use hypothesis-only evaluation')
    parser.add_argument('--max_eval_samples', type=int, default=None,
                        help='Limit eval samples')
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--max_length', type=int, default=128)
    args = parser.parse_args()

    # Load dataset
    multinli_dir = find_multinli_dir()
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
    print(f'Loading model from {args.model_dir}')
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir, num_labels=3)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)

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

    # Evaluate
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

        eval_trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir='./tmp_eval',
                per_device_eval_batch_size=args.batch_size,
                do_eval=True,
            ),
            eval_dataset=featurized,
            tokenizer=tokenizer,
            compute_metrics=compute_accuracy
        )

        results = eval_trainer.evaluate()
        print(f'{short_name} results:', results)
        
        all_results[short_name] = results

    print('\n' + '='*80)
    print('SUMMARY')
    print('='*80)
    for split_name, results in all_results.items():
        acc = results.get('eval_accuracy', 'N/A')
        print(f'{split_name}: {acc:.4f}' if isinstance(acc, float) else f'{split_name}: {acc}')


if __name__ == '__main__':
    main()
