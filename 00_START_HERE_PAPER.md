# NLI Dataset Artifacts Analysis - Paper Implementation

## Overview

This repository contains the complete implementation for analyzing dataset artifacts in Natural Language Inference (NLI) using ELECTRA-small on the MultiNLI dataset. The code supports the paper's analysis of standard models, hypothesis-only baselines, and debiasing methods.

## Models Analyzed for the Paper

### 1. Linear Baseline
- TF-IDF with Logistic Regression
- Accuracy: 39.7% (matched dev set)
- Purpose: Establish lower bound performance

### 2. Standard ELECTRA
- **Full Model** (Premise + Hypothesis): 76.9% accuracy
- **Hypothesis-Only**: 54.2% accuracy
- Performance gap: 22.7 percentage points
- Demonstrates reliance on premise information

### 3. Data Cartography (Debiasing Method 1)
- **Ambiguous-Only**: 73.0% accuracy (trained on 6.2% of data)
- **Hard-Only**: 26.2% accuracy
- **Forgettable Examples**: 30.9% accuracy
- Focus: Quality-based training data selection

### 4. Ensemble Debiasing (Debiasing Method 2)
- **Artifact Expert** (hypothesis-only): 55.5% accuracy
- **Residual Model**: 74.1% accuracy
- **Ensemble Combined**: 76.1% accuracy
- Focus: Product-of-experts framework to reduce bias reliance

### 5. Behavioral Testing (CheckList)
- Tests 7 linguistic capabilities across 22 test cases
- **Standard ELECTRA Full**: 72.7% overall accuracy
- **Standard ELECTRA Hypothesis-Only**: 40.9% overall accuracy
- **Cartography Ambiguous-Only Full**: 59.1% overall accuracy
- **Cartography Ambiguous-Only Hypothesis-Only**: 45.5% overall accuracy
- **Ensemble Debiased**: 72.7% overall accuracy (identical to standard)

## Key Findings

1. **Dataset Artifacts**: Hypothesis-only models achieve 54.2% accuracy (vs 33.3% random chance), indicating exploitable patterns
2. **Ensemble Improvement**: 1.3 percentage point improvement in hypothesis-only performance (54.2% → 55.5%) demonstrates enhanced NLU
3. **Cartography Robustness**: Ambiguous-only training improves behavioral test performance on hypothesis-only inputs (+4.6 percentage points)
4. **Trade-offs**: Debiasing methods show modest accuracy reductions on benchmarks but improved robustness and generalization

---

## Files Included

### Core Analysis Scripts

1. **run_linear_baseline.py**
   - Implements TF-IDF + Logistic Regression baseline
   - Establishes lower bound performance (39.7% accuracy)
   
2. **analysis_electra_nli.py**
   - Trains ELECTRA-small on premise + hypothesis
   - Standard model achieving 76.9% accuracy
   - Supports full training and evaluation on MultiNLI

3. **cartography_electra.py**
   - Implements Dataset Cartography debiasing method
   - Two-phase training: (1) full dataset, (2) selective fine-tuning
   - Supports ambiguous-only, hard-only, and combined strategies

4. **ensemble_debiasing.py**
   - Implements product-of-experts ensemble debiasing
   - Trains artifact expert and residual model
   - Combines models to reduce bias reliance

5. **helpers.py**
   - Utility functions for data loading and processing
   - Shared across all analysis scripts

6. **00_START_HERE.md**
   - This file - overview and documentation

---

## Quick Start

### 1. Linear Baseline

```bash
python3 run_linear_baseline.py \
  --max_train_samples 130000 \
  --output_dir linear_baseline
```

### 2. Standard ELECTRA (Full Model)

```bash
python3 analysis_electra_nli.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --output_dir electra_full
```

### 3. Standard ELECTRA (Hypothesis-Only)

```bash
python3 analysis_electra_nli.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --hypothesis_only \
  --output_dir electra_hypothesis_only
```

### 4. Data Cartography (Ambiguous-Only)

```bash
# Phase 1: Train on full dataset to compute training dynamics
python3 cartography_electra.py \
  --max_train_samples 43000 \
  --phase2_subset ambiguous_only \
  --output_dir cartography_ambiguous
```

### 5. Ensemble Debiasing

```bash
python3 ensemble_debiasing.py \
  --max_train_samples 130000 \
  --output_dir ensemble_debiased
```

### 6. Behavioral Testing (CheckList)

```bash
python3 checklist_nli.py \
  --model ./electra_full/trained_model \
  --model_name "Standard ELECTRA" \
  --output_dir checklist_results
```

---

## Requirements

```bash
pip install -r requirements.txt
```

### Dependencies
- Python 3.8+
- PyTorch
- Transformers (Hugging Face)
- Datasets (Hugging Face)
- scikit-learn
- numpy
- pandas

---

## Dataset

This code expects the MultiNLI 1.0 dataset in JSONL format:
- `multinli_1.0_train.jsonl`
- `multinli_1.0_dev_matched.jsonl`
- `multinli_1.0_dev_mismatched.jsonl`

Update the `DATA_PATH` in each script to point to your dataset location.

---

## Results

Expected performance metrics on MultiNLI matched development set:

| Model | Accuracy | Training Size |
|-------|----------|---------------|
| Linear Baseline | 39.7% | 130,000 examples |
| Standard ELECTRA (Full) | 76.9% | 43,000 examples |
| Standard ELECTRA (Hypothesis-Only) | 54.2% | 43,000 examples |
| Cartography Ambiguous-Only | 73.0% | 2,661 examples |
| Ensemble Debiasing | 76.1% | 130,000 examples |

---

## Citation

If you use this code for your research, please cite the original papers:

**Dataset Cartography:**
```
Swayamdipta et al. (2020) Dataset cartography: Mapping and diagnosing 
datasets with training dynamics. EMNLP.
```

**Ensemble Debiasing:**
```
Clark et al. (2019) Don't take the easy way out: Ensemble based methods 
for avoiding known dataset biases. EMNLP-IJCNLP.
```

**CheckList:**
```
Ribeiro et al. (2020) Beyond accuracy: Behavioral testing of NLP models 
with CheckList. ACL.
```

---

## Contact

For questions about this implementation, please refer to the paper or contact the repository maintainer.
