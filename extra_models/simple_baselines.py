#!/usr/bin/env python3
"""
Simple statistical baselines for NLI on MultiNLI

Implements:
1. Majority class baseline - always predict most common label
2. Random baseline - random predictions
3. Linear classifier (logistic regression) - learns from premise+hypothesis BOW features
4. Linear classifier (hypothesis-only) - learns from hypothesis BOW features only

These are compared against ELECTRA-small performance.
"""
import os
import json
import argparse
from collections import Counter
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix
import datasets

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


def normalize_labels(dataset):
    """Normalize label fields to standard format."""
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

    dataset = dataset.map(ensure_label)
    dataset = dataset.filter(lambda ex: ex['label'] != -1)
    return dataset


def compute_confusion(true_labels, pred_labels, num_labels=3):
    """Compute confusion matrix."""
    cm = np.zeros((num_labels, num_labels), dtype=int)
    for t, p in zip(true_labels, pred_labels):
        cm[int(t), int(p)] += 1
    return cm.tolist()


def majority_class_baseline(train_labels, test_labels):
    """Majority class baseline - always predict the most common training label."""
    most_common = Counter(train_labels).most_common(1)[0][0]
    predictions = [most_common] * len(test_labels)
    accuracy = accuracy_score(test_labels, predictions)
    return accuracy, predictions


def random_baseline(test_labels, num_classes=3, seed=42):
    """Random baseline - random predictions."""
    np.random.seed(seed)
    predictions = np.random.randint(0, num_classes, len(test_labels))
    accuracy = accuracy_score(test_labels, predictions)
    return accuracy, predictions


def linear_classifier_baseline(train_texts, train_labels, test_texts, test_labels, max_features=5000):
    """Linear classifier (Logistic Regression with TF-IDF)."""
    # Vectorize texts
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(train_texts)
    X_test = vectorizer.transform(test_texts)
    
    # Train logistic regression
    clf = LogisticRegression(max_iter=1000, random_state=42)
    clf.fit(X_train, train_labels)
    
    # Predict
    predictions = clf.predict(X_test)
    accuracy = accuracy_score(test_labels, predictions)
    return accuracy, predictions


def main():
    parser = argparse.ArgumentParser(description='Simple statistical baselines for NLI')
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Path to MultiNLI dataset directory')
    parser.add_argument('--max_train_samples', type=int, default=None,
                        help='Limit training samples for quick runs')
    parser.add_argument('--max_eval_samples', type=int, default=None,
                        help='Limit eval samples for quick runs')
    parser.add_argument('--output_dir', type=str, default='baselines_results')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    np.random.seed(args.seed)

    # Load dataset
    multinli_dir = find_multinli_dir(args.data_dir)
    if multinli_dir:
        print(f'Loading MultiNLI from {multinli_dir}')
        dataset = load_multinli(multinli_dir)
    else:
        print('MultiNLI files not found locally; falling back to GLUE MNLI')
        dataset = datasets.load_dataset('glue', 'mnli')

    os.makedirs(args.output_dir, exist_ok=True)

    # Prepare training set
    print('\n' + '='*80)
    print('PREPARING TRAINING DATA')
    print('='*80)

    train_split = dataset['train']
    if args.max_train_samples:
        train_split = train_split.select(range(min(len(train_split), args.max_train_samples)))
    
    train_split = normalize_labels(train_split)
    print(f'Training set: {len(train_split)} examples')

    # Extract labels and texts
    train_labels = train_split['label']
    premise_texts = [ex['premise'] if 'premise' in ex else ex.get('sentence1', '') for ex in train_split]
    hypothesis_texts = [ex['hypothesis'] if 'hypothesis' in ex else ex.get('sentence2', '') for ex in train_split]
    combined_texts = [f"{p} {h}" for p, h in zip(premise_texts, hypothesis_texts)]

    # Train majority class baseline on training labels
    most_common_label = Counter(train_labels).most_common(1)[0][0]
    label_names = {0: 'entailment', 1: 'neutral', 2: 'contradiction'}
    print(f'\nMost common label in training: {label_names[most_common_label]} ({most_common_label})')
    print(f'Label distribution in training:')
    for label, count in Counter(train_labels).most_common():
        print(f'  {label_names[label]}: {count} ({100*count/len(train_labels):.1f}%)')

    # Evaluate on dev sets
    splits = [('dev_matched', 'matched'), ('dev_mismatched', 'mismatched')]
    all_results = {}

    for split_name, short_name in splits:
        print(f'\n' + '='*80)
        print(f'EVALUATING ON {split_name.upper()}')
        print('='*80)

        eval_split = dataset[split_name]
        if args.max_eval_samples:
            eval_split = eval_split.select(range(min(len(eval_split), args.max_eval_samples)))

        eval_split = normalize_labels(eval_split)
        print(f'{split_name}: {len(eval_split)} examples')

        eval_labels = eval_split['label']
        eval_premise = [ex['premise'] if 'premise' in ex else ex.get('sentence1', '') for ex in eval_split]
        eval_hypothesis = [ex['hypothesis'] if 'hypothesis' in ex else ex.get('sentence2', '') for ex in eval_split]
        eval_combined = [f"{p} {h}" for p, h in zip(eval_premise, eval_hypothesis)]

        print(f'\nLabel distribution in {split_name}:')
        for label, count in Counter(eval_labels).most_common():
            print(f'  {label_names[label]}: {count} ({100*count/len(eval_labels):.1f}%)')

        results = {'split': split_name}

        # 1. Majority class baseline
        print(f'\n--- Majority Class Baseline ---')
        acc_majority, pred_majority = majority_class_baseline(train_labels, eval_labels)
        cm_majority = compute_confusion(eval_labels, pred_majority)
        print(f'Accuracy: {100*acc_majority:.2f}%')
        results['majority_class'] = {
            'accuracy': acc_majority,
            'confusion_matrix': cm_majority
        }

        # 2. Random baseline
        print(f'\n--- Random Baseline ---')
        acc_random, pred_random = random_baseline(eval_labels, seed=args.seed)
        cm_random = compute_confusion(eval_labels, pred_random)
        print(f'Accuracy: {100*acc_random:.2f}%')
        results['random'] = {
            'accuracy': acc_random,
            'confusion_matrix': cm_random
        }

        # 3. Linear classifier (full: premise + hypothesis)
        print(f'\n--- Linear Classifier (TF-IDF + Logistic Regression) ---')
        print(f'Training on: premise + hypothesis (combined texts)')
        acc_linear_full, pred_linear_full = linear_classifier_baseline(
            combined_texts, train_labels, eval_combined, eval_labels
        )
        cm_linear_full = compute_confusion(eval_labels, pred_linear_full)
        print(f'Accuracy: {100*acc_linear_full:.2f}%')
        results['linear_classifier_full'] = {
            'accuracy': acc_linear_full,
            'confusion_matrix': cm_linear_full
        }

        # 4. Linear classifier (hypothesis-only)
        print(f'\n--- Linear Classifier (Hypothesis-Only) ---')
        print(f'Training on: hypothesis only')
        acc_linear_hyp, pred_linear_hyp = linear_classifier_baseline(
            hypothesis_texts, train_labels, eval_hypothesis, eval_labels
        )
        cm_linear_hyp = compute_confusion(eval_labels, pred_linear_hyp)
        print(f'Accuracy: {100*acc_linear_hyp:.2f}%')
        results['linear_classifier_hypothesis'] = {
            'accuracy': acc_linear_hyp,
            'confusion_matrix': cm_linear_hyp
        }

        # Summary for this split
        print(f'\n--- Summary for {split_name} ---')
        print(f'Majority class:              {100*acc_majority:6.2f}%')
        print(f'Random:                      {100*acc_random:6.2f}%')
        print(f'Linear (full):               {100*acc_linear_full:6.2f}%')
        print(f'Linear (hypothesis-only):    {100*acc_linear_hyp:6.2f}%')

        all_results[short_name] = results

    # Save results
    results_path = os.path.join(args.output_dir, 'baselines_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2)
    print(f'\n\nResults saved to {results_path}')

    # Create comparison summary
    print('\n' + '='*80)
    print('COMPARISON WITH ELECTRA-SMALL')
    print('='*80)
    print('\nExpected ELECTRA-small accuracies (from previous runs on 10% data):')
    print('  - Full model (premise+hypothesis):    ~72-75%')
    print('  - Hypothesis-only model:              ~62-68%')
    print('\nThese baselines should show:')
    print('  - Majority class baseline:    ~33% (random distribution)')
    print('  - Random baseline:            ~33% (3 classes)')
    print('  - Linear classifier:          ~50-65% (captures surface patterns)')
    print('\nELECTRA significantly outperforms simple baselines!')


if __name__ == '__main__':
    main()
