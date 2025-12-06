#!/usr/bin/env python3
"""
Hypothesis-only baseline for NLI using BiLSTM encoder + MLP classifier.

Implements the methodology from Conneau et al. (2017) InferSent:
- Uses BiLSTM encoder with max-pooling over hidden states
- Trains classifier on hypothesis representation only
- Uses GloVe 300-dim embeddings from Common Crawl
- Optimizes via SGD with learning rate decay and early stopping
"""

import os
import json
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

import datasets
from nltk.tokenize import word_tokenize
import nltk

# Download NLTK tokenizer if not present (try punkt_tab first, fallback to punkt, then simple split)
def _ensure_tokenizer():
    try:
        nltk.data.find('tokenizers/punkt_tab')
        return True
    except LookupError:
        pass
    
    try:
        nltk.data.find('tokenizers/punkt')
        return True
    except LookupError:
        pass
    
    print('Downloading NLTK punkt_tab tokenizer...')
    try:
        nltk.download('punkt_tab', quiet=True)
        return True
    except Exception:
        pass
    
    try:
        nltk.download('punkt', quiet=True)
        return True
    except Exception:
        print('WARNING: Could not download NLTK tokenizers. Falling back to simple whitespace tokenization.')
        return False

_tokenizer_available = _ensure_tokenizer()

def safe_word_tokenize(text):
    """Tokenize text using NLTK if available, else simple whitespace split."""
    if _tokenizer_available:
        try:
            return word_tokenize(text)
        except Exception:
            pass
    # Fallback to simple tokenization
    return text.split()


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


def load_glove_embeddings(glove_path, vocab_size=100000):
    """Load GloVe embeddings from file. If file not found, returns None (will use random init)."""
    if not os.path.exists(glove_path):
        print(f"WARNING: GloVe embeddings not found at {glove_path}. Using random initialization.")
        return None, {}
    
    embeddings = []
    word_to_idx = {'<PAD>': 0, '<UNK>': 1}
    
    with open(glove_path, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= vocab_size - 2:  # -2 for PAD and UNK tokens
                break
            parts = line.rstrip().split()
            word = parts[0]
            vector = list(map(float, parts[1:]))
            word_to_idx[word] = len(word_to_idx)
            embeddings.append(vector)
    
    if not embeddings:
        print("ERROR: Could not load any GloVe vectors. Ensure glove file is properly formatted.")
        return None, word_to_idx
    
    embedding_dim = len(embeddings[0])
    
    # Add PAD and UNK vectors
    pad_vector = np.zeros(embedding_dim)
    unk_vector = np.random.randn(embedding_dim) * 0.1
    
    embeddings_array = np.vstack([pad_vector, unk_vector, np.array(embeddings)])
    
    return embeddings_array, word_to_idx


class HypothesisOnlyNLIDataset(Dataset):
    """Dataset that extracts hypotheses and labels, tokenizes and maps to GloVe indices."""
    
    def __init__(self, dataset_split, word_to_idx, max_length=None):
        self.hypotheses = []
        self.labels = []
        self.word_to_idx = word_to_idx
        self.max_length = max_length or 50
        
        label_map = {'entailment': 0, 'neutral': 1, 'contradiction': 2}
        
        for example in dataset_split:
            # Extract hypothesis
            if 'hypothesis' in example:
                hyp = example['hypothesis']
            elif 'sentence2' in example:
                hyp = example['sentence2']
            else:
                continue
            
            # Extract and normalize label
            label = None
            if 'label' in example:
                label = example['label']
            elif 'gold_label' in example:
                label = example['gold_label']
            else:
                continue
            
            # Convert label to int
            if isinstance(label, str):
                label = label_map.get(label.lower().strip(), -1)
            else:
                label = int(label)
            
            if label == -1 or label not in {0, 1, 2}:
                continue
            
            # Tokenize hypothesis
            tokens = safe_word_tokenize(hyp.lower())
            # Map to indices
            token_ids = [self.word_to_idx.get(t, self.word_to_idx.get('<UNK>', 1)) for t in tokens]
            # Truncate or pad
            if len(token_ids) > self.max_length:
                token_ids = token_ids[:self.max_length]
            
            self.hypotheses.append(token_ids)
            self.labels.append(label)
    
    def __len__(self):
        return len(self.hypotheses)
    
    def __getitem__(self, idx):
        hyp_ids = self.hypotheses[idx]
        label = self.labels[idx]
        length = len(hyp_ids)
        
        # Pad to max_length
        padded = hyp_ids + [0] * (self.max_length - len(hyp_ids))
        
        return {
            'input_ids': torch.tensor(padded, dtype=torch.long),
            'length': torch.tensor(length, dtype=torch.long),
            'label': torch.tensor(label, dtype=torch.long)
        }


class BiLSTMClassifier(nn.Module):
    """BiLSTM encoder with max-pooling and MLP classifier."""
    
    def __init__(self, embedding_matrix, hidden_size=2048, num_classes=3, dropout=0.0):
        super().__init__()
        
        embedding_dim = embedding_matrix.shape[1]
        vocab_size = embedding_matrix.shape[0]
        
        # Embedding layer initialized with GloVe
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.embedding.weight.data.copy_(torch.from_numpy(embedding_matrix).float())
        
        # BiLSTM encoder
        self.bilstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
            dropout=dropout
        )
        
        # MLP classifier on top of pooled representation
        bilstm_output_dim = hidden_size * 2  # bidirectional
        self.mlp = nn.Sequential(
            nn.Linear(bilstm_output_dim, bilstm_output_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(bilstm_output_dim, num_classes)
        )
    
    def forward(self, input_ids, lengths):
        """
        Args:
            input_ids: [batch_size, max_length]
            lengths: [batch_size] actual lengths (for packing)
        """
        # Embed
        embedded = self.embedding(input_ids)  # [batch, max_len, emb_dim]
        
        # Pack sequences for BiLSTM
        packed_embedded = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        
        # BiLSTM
        packed_output, (hidden_state, cell_state) = self.bilstm(packed_embedded)
        
        # Unpack
        output, output_lengths = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True)
        # output: [batch, max_len, hidden_size*2]
        
        # Max-pool over time steps using the actual output lengths
        pooled = torch.zeros(output.size(0), output.size(2), device=output.device)
        for i, length in enumerate(output_lengths):
            if length > 0:
                pooled[i] = torch.max(output[i, :length, :], dim=0)[0]
        
        # MLP classifier
        logits = self.mlp(pooled)
        return logits


def train_epoch(model, train_loader, optimizer, device, criterion):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch in tqdm(train_loader, desc='Training'):
        input_ids = batch['input_ids'].to(device)
        lengths = batch['length'].to(device)
        labels = batch['label'].to(device)
        
        # Forward
        logits = model(input_ids, lengths)
        loss = criterion(logits, labels)
        
        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    
    avg_loss = total_loss / len(train_loader)
    accuracy = correct / total
    return avg_loss, accuracy


def evaluate(model, eval_loader, device, criterion):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(eval_loader, desc='Evaluating'):
            input_ids = batch['input_ids'].to(device)
            lengths = batch['length'].to(device)
            labels = batch['label'].to(device)
            
            logits = model(input_ids, lengths)
            loss = criterion(logits, labels)
            
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(eval_loader)
    accuracy = correct / total
    
    return avg_loss, accuracy, np.array(all_preds), np.array(all_labels)


def compute_confusion_matrix(true_labels, pred_labels, num_labels=3):
    cm = np.zeros((num_labels, num_labels), dtype=int)
    for t, p in zip(true_labels, pred_labels):
        cm[int(t), int(p)] += 1
    return cm


def compute_per_class_metrics(true_labels, pred_labels, num_labels=3):
    """Compute precision, recall, F1 per class."""
    metrics = {}
    for i in range(num_labels):
        tp = int(np.sum((pred_labels == i) & (true_labels == i)))
        fp = int(np.sum((pred_labels == i) & (true_labels != i)))
        fn = int(np.sum((pred_labels != i) & (true_labels == i)))
        support = int(np.sum(true_labels == i))

        precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        metrics[i] = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'support': support
        }
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', type=str, default=None,
                        help='Path to MultiNLI jsonl directory')
    parser.add_argument('--glove_path', type=str, default=None,
                        help='Path to GloVe embeddings file (optional; if not provided, uses random init)')
    parser.add_argument('--output_dir', type=str, default='hypothesis_only_results')
    parser.add_argument('--hidden_size', type=int, default=512,
                        help='BiLSTM hidden size (reduced from 2048 for faster runs)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size (reduced default to lower memory use)')
    parser.add_argument('--num_epochs', type=int, default=5,
                        help='Number of training epochs (reduced from 20 for quicker runs)')
    parser.add_argument('--learning_rate', type=float, default=0.1)
    parser.add_argument('--lr_decay', type=float, default=0.99)
    parser.add_argument('--early_stop_lr', type=float, default=1e-5)
    parser.add_argument('--dropout', type=float, default=0.0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--max_train_samples', type=int, default=None)
    args = parser.parse_args()

    # Set seed
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Find and load dataset
    multinli_dir = find_multinli_dir(args.data_dir)
    if not multinli_dir:
        raise FileNotFoundError('Could not find MultiNLI dataset')
    
    print(f'Loading MultiNLI from {multinli_dir}')
    dataset = load_multinli(multinli_dir)

    # Load GloVe embeddings
    print('Loading GloVe embeddings...')
    if args.glove_path:
        embedding_matrix, word_to_idx = load_glove_embeddings(args.glove_path)
        if embedding_matrix is None:
            print(f"WARNING: GloVe embeddings not found at {args.glove_path}. Using random initialization.")
            # Fall back to random initialization
            vocab_size = 100000
            embedding_dim = 300
            embedding_matrix = np.random.randn(vocab_size, embedding_dim).astype(np.float32) * 0.1
            word_to_idx = {f'word_{i}': i for i in range(vocab_size - 2)}
            word_to_idx['<PAD>'] = 0
            word_to_idx['<UNK>'] = 1
    else:
        print('WARNING: No GloVe path provided. Using random 300-dim embeddings.')
        # Create a random embedding matrix (simulate GloVe 300-dim)
        vocab_size = 100000
        embedding_dim = 300
        embedding_matrix = np.random.randn(vocab_size, embedding_dim).astype(np.float32) * 0.1
        word_to_idx = {f'word_{i}': i for i in range(vocab_size - 2)}
        word_to_idx['<PAD>'] = 0
        word_to_idx['<UNK>'] = 1
    
    
    print(f'Embedding matrix shape: {embedding_matrix.shape}')
    print(f'Vocabulary size: {len(word_to_idx)}')

    # Prepare datasets
    print('\nPreparing training dataset...')
    train_split = dataset['train']
    if args.max_train_samples:
        train_split = train_split.select(range(min(len(train_split), args.max_train_samples)))
    train_dataset = HypothesisOnlyNLIDataset(train_split, word_to_idx)
    print(f'Training examples: {len(train_dataset)}')

    print('Preparing dev_matched dataset...')
    dev_matched_dataset = HypothesisOnlyNLIDataset(dataset['dev_matched'], word_to_idx)
    print(f'Dev matched examples: {len(dev_matched_dataset)}')

    print('Preparing dev_mismatched dataset...')
    dev_mismatched_dataset = HypothesisOnlyNLIDataset(dataset['dev_mismatched'], word_to_idx)
    print(f'Dev mismatched examples: {len(dev_mismatched_dataset)}')

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    dev_matched_loader = DataLoader(dev_matched_dataset, batch_size=args.batch_size, shuffle=False)
    dev_mismatched_loader = DataLoader(dev_mismatched_dataset, batch_size=args.batch_size, shuffle=False)

    # Initialize model
    print('\nInitializing BiLSTM model...')
    model = BiLSTMClassifier(
        embedding_matrix,
        hidden_size=args.hidden_size,
        num_classes=3,
        dropout=args.dropout
    ).to(args.device)
    print(f'Model: {model}')

    # Optimizer and loss
    optimizer = optim.SGD(model.parameters(), lr=args.learning_rate)
    criterion = nn.CrossEntropyLoss()

    os.makedirs(args.output_dir, exist_ok=True)

    # Training loop with learning rate decay and early stopping
    print('\n' + '='*80)
    print('TRAINING PHASE')
    print('='*80)
    
    best_dev_matched_acc = 0
    patience_count = 0
    current_lr = args.learning_rate
    training_log = []

    for epoch in range(args.num_epochs):
        print(f'\nEpoch {epoch+1}/{args.num_epochs} (lr={current_lr:.2e})')
        
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, args.device, criterion)
        print(f'Train loss: {train_loss:.4f}, Train acc: {train_acc:.4f}')

        # Evaluate on dev_matched
        dev_matched_loss, dev_matched_acc, _, _ = evaluate(model, dev_matched_loader, args.device, criterion)
        print(f'Dev matched loss: {dev_matched_loss:.4f}, Dev matched acc: {dev_matched_acc:.4f}')

        log_entry = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'dev_matched_loss': dev_matched_loss,
            'dev_matched_acc': dev_matched_acc,
            'learning_rate': current_lr
        }
        training_log.append(log_entry)

        # Early stopping: if dev accuracy decreases, decay learning rate
        if dev_matched_acc < best_dev_matched_acc:
            patience_count += 1
            current_lr *= (1 - args.lr_decay)
            print(f'Dev accuracy decreased. Decaying LR to {current_lr:.2e}')
            
            # Update optimizer learning rate
            for param_group in optimizer.param_groups:
                param_group['lr'] = current_lr
            
            # Stop if LR falls below threshold
            if current_lr < args.early_stop_lr:
                print(f'Learning rate below threshold ({args.early_stop_lr}). Stopping training.')
                break
        else:
            best_dev_matched_acc = dev_matched_acc
            patience_count = 0

    # Save training log
    log_path = os.path.join(args.output_dir, 'training_log.json')
    with open(log_path, 'w', encoding='utf-8') as f:
        json.dump(training_log, f, indent=2)

    # Save model
    model_path = os.path.join(args.output_dir, 'model.pt')
    torch.save(model.state_dict(), model_path)
    print(f'\nModel saved to {model_path}')

    # ===== EVALUATION PHASE =====
    print('\n' + '='*80)
    print('EVALUATION PHASE')
    print('='*80)

    all_results = {}

    for split_name, split_loader, _ in [
        ('dev_matched', dev_matched_loader, dev_matched_dataset),
        ('dev_mismatched', dev_mismatched_loader, dev_mismatched_dataset)
    ]:
        print(f'\nEvaluating on {split_name}...')
        eval_loss, eval_acc, preds, labels = evaluate(model, split_loader, args.device, criterion)
        
        print(f'{split_name} loss: {eval_loss:.4f}, {split_name} acc: {eval_acc:.4f}')

        # Compute confusion matrix and per-class metrics
        cm = compute_confusion_matrix(labels, preds, num_labels=3)
        per_class = compute_per_class_metrics(labels, preds, num_labels=3)

        print(f'Confusion matrix:\n{cm}')
        print('Per-class metrics:')
        label_names = ['entailment', 'neutral', 'contradiction']
        for i, name in enumerate(label_names):
            metrics = per_class[i]
            print(f'  {name}: P={metrics["precision"]:.3f}, R={metrics["recall"]:.3f}, F1={metrics["f1"]:.3f}')

        all_results[split_name] = {
            'loss': eval_loss,
            'accuracy': eval_acc,
            'confusion_matrix': cm.tolist(),
            'per_class_metrics': per_class
        }

        # Save per-split results
        split_results_path = os.path.join(args.output_dir, f'results_{split_name}.json')
        with open(split_results_path, 'w', encoding='utf-8') as f:
            json.dump(all_results[split_name], f, indent=2)

    # Save summary
    summary_path = os.path.join(args.output_dir, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2)

    print(f'\nResults saved to {args.output_dir}')


if __name__ == '__main__':
    main()
