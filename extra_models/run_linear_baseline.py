#!/usr/bin/env python3
"""
Run only the linear classifier baseline (TF-IDF + Logistic Regression)
on the MultiNLI dataset for quick baseline establishment.
"""

import argparse
import json
import os
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import numpy as np

def load_nli_dataset(jsonl_file, max_samples=None):
    """
    Load NLI dataset from JSONL file.
    
    Args:
        jsonl_file: Path to JSONL file
        max_samples: Max number of samples to load
    
    Returns:
        List of examples with 'premise', 'hypothesis', 'label' fields
    """
    examples = []
    
    label_map = {'entailment': 0, 'neutral': 1, 'contradiction': 2}
    
    with open(jsonl_file, 'r') as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            
            data = json.loads(line)
            
            # Handle different field names
            premise = data.get('premise') or data.get('sentence1', '')
            hypothesis = data.get('hypothesis') or data.get('sentence2', '')
            
            # Handle label
            raw_label = data.get('label') or data.get('gold_label', -1)
            if isinstance(raw_label, str):
                label = label_map.get(raw_label.lower(), -1)
            else:
                label = int(raw_label) if raw_label != '-' else -1
            
            if label >= 0:  # Only include labeled examples
                examples.append({
                    'premise': premise,
                    'hypothesis': hypothesis,
                    'label': label
                })
    
    return examples


def linear_classifier_baseline(train_dataset, eval_dataset, output_dir="linear_baseline", max_features=5000):
    """
    Train a linear classifier (TF-IDF + Logistic Regression) baseline.
    
    Args:
        train_dataset: List of training examples with 'premise', 'hypothesis', 'label' fields
        eval_dataset: List of evaluation examples
        output_dir: Directory to save results
        max_features: Max features for TF-IDF vectorizer
    """
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    print(f"[Linear Baseline] Training on {len(train_dataset)} examples...")
    
    # Prepare text data: concatenate premise and hypothesis
    train_texts = [
        f"{example.get('premise', '')} {example.get('hypothesis', '')}"
        for example in train_dataset
    ]
    train_labels = [example['label'] for example in train_dataset]
    
    eval_texts = [
        f"{example.get('premise', '')} {example.get('hypothesis', '')}"
        for example in eval_dataset
    ]
    eval_labels = [example['label'] for example in eval_dataset]
    
    # TF-IDF Vectorization
    print(f"[Linear Baseline] Vectorizing text with TF-IDF (max_features={max_features})...")
    vectorizer = TfidfVectorizer(max_features=max_features, stop_words='english')
    X_train = vectorizer.fit_transform(train_texts)
    X_eval = vectorizer.transform(eval_texts)
    
    # Train Logistic Regression
    print(f"[Linear Baseline] Training Logistic Regression...")
    clf = LogisticRegression(max_iter=1000, random_state=42, n_jobs=-1)
    clf.fit(X_train, train_labels)
    
    # Evaluate
    print(f"[Linear Baseline] Evaluating...")
    train_preds = clf.predict(X_train)
    eval_preds = clf.predict(X_eval)
    
    train_acc = accuracy_score(train_labels, train_preds)
    eval_acc = accuracy_score(eval_labels, eval_preds)
    
    print(f"[Linear Baseline] Train accuracy: {train_acc:.4f}")
    print(f"[Linear Baseline] Eval accuracy: {eval_acc:.4f}")
    
    # Save results
    results = {
        "model": "Linear Classifier (TF-IDF + Logistic Regression)",
        "train_accuracy": float(train_acc),
        "eval_accuracy": float(eval_acc),
        "max_features": max_features,
        "num_train_examples": len(train_dataset),
        "num_eval_examples": len(eval_dataset),
        "confusion_matrix": confusion_matrix(eval_labels, eval_preds).tolist(),
        "classification_report": classification_report(eval_labels, eval_preds, output_dict=True)
    }
    
    with open(os.path.join(output_dir, 'linear_baseline_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"[Linear Baseline] Results saved to {output_dir}/linear_baseline_results.json")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Run linear classifier baseline")
    parser.add_argument('--data_dir', type=str, default='/Users/josephine-school/Downloads/multinli_1.0',
                        help='Path to MultiNLI dataset directory')
    parser.add_argument('--max_train_samples', type=int, default=43000,
                        help='Max number of training samples to use')
    parser.add_argument('--max_eval_samples', type=int, default=1000,
                        help='Max number of evaluation samples to use')
    parser.add_argument('--max_features', type=int, default=5000,
                        help='Max features for TF-IDF vectorizer')
    parser.add_argument('--output_dir', type=str, default='linear_baseline',
                        help='Output directory for results')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("LINEAR CLASSIFIER BASELINE")
    print("=" * 60)
    print(f"Data directory: {args.data_dir}")
    print(f"Max train samples: {args.max_train_samples}")
    print(f"Max eval samples: {args.max_eval_samples}")
    print(f"Max features: {args.max_features}")
    print(f"Output directory: {args.output_dir}")
    print("=" * 60)
    
    # Load datasets
    print("\n[Setup] Loading datasets...")
    train_file = os.path.join(args.data_dir, 'multinli_1.0_train.jsonl')
    eval_file = os.path.join(args.data_dir, 'multinli_1.0_dev_matched.jsonl')
    
    train_dataset = load_nli_dataset(train_file, max_samples=args.max_train_samples)
    eval_dataset = load_nli_dataset(eval_file, max_samples=args.max_eval_samples)
    
    print(f"[Setup] Train examples: {len(train_dataset)}")
    print(f"[Setup] Eval examples: {len(eval_dataset)}")
    
    # Run linear classifier baseline
    results = linear_classifier_baseline(
        train_dataset,
        eval_dataset,
        output_dir=args.output_dir,
        max_features=args.max_features
    )
    
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"Model: {results['model']}")
    print(f"Train Accuracy: {results['train_accuracy']:.4f}")
    print(f"Eval Accuracy: {results['eval_accuracy']:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
