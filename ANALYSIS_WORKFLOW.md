# NLI Analysis Workflow: Complete Pipeline

Complete analysis workflow for understanding NLI model robustness using ELECTRA-small on MultiNLI.

## Workflow Overview

```
Phase 1: Simple Baselines (establish lower bounds)
    ├─ Majority class baseline
    ├─ Random baseline
    └─ Linear classifier (TF-IDF + Logistic Regression)

Phase 2: ELECTRA-small Models (main analysis)
    ├─ Full model (premise + hypothesis)
    └─ Hypothesis-only model

Phase 3: Behavioral Testing (CheckList)
    ├─ Full model behavioral tests
    └─ Hypothesis-only model behavioral tests

Phase 4: Robustification (improve model via forgettable examples)
    ├─ Train on full data (Phase 1) + identify forgettable examples
    └─ Fine-tune on forgettable examples only (Phase 2)

Phase 5: Evaluate Robustified Model
    ├─ Robustified full model
    ├─ Robustified hypothesis-only (optional)
    └─ CheckList on robustified models
```

---

## Complete Commands (Sequential)

### Step 1: Run Simple Baselines

```bash
python3 simple_baselines.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --output_dir baselines_10pct
```

**Expected output:**
```
Majority class:              33.33%  (random chance for 3 classes)
Random:                      33.33%
Linear (full):               50-60%
Linear (hypothesis-only):    45-55%
```

**Output files:**
- `baselines_10pct/baselines_results.json` — baseline accuracies & confusion matrices

---

### Step 2: Train ELECTRA-small (Full Model)

```bash
python3 analysis_electra_nli.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --batch_size 16 \
  --num_epochs 2 \
  --output_dir electra_full_10pct
```

**Expected output:**
- Dev matched: ~72-75%
- Dev mismatched: ~70-73%

**Output files:**
- `electra_full_10pct/trained_model/` — fine-tuned model weights
- `electra_full_10pct/metrics_matched.json`, `metrics_mismatched.json`
- `electra_full_10pct/predictions_matched.jsonl`, `predictions_mismatched.jsonl`

---

### Step 3: Train ELECTRA-small (Hypothesis-Only)

```bash
python3 analysis_electra_hypothesis_only.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --batch_size 16 \
  --num_epochs 2 \
  --output_dir electra_hyp_10pct
```

**Expected output:**
- Dev matched: ~62-68%
- Dev mismatched: ~60-66%

**Note:** ~5-10% lower than full model (shows premise importance)

---

### Step 4: Run CheckList on Full Model

```bash
python3 checklist_nli.py \
  --model ./electra_full_10pct/trained_model \
  --model_name "ELECTRA-small (Full)" \
  --output_dir checklist_full_10pct
```

**Output files:**
- `checklist_full_10pct/checklist_results.json` — per-capability accuracies
- `checklist_full_10pct/test_cases.jsonl` — all 50 test cases

---

### Step 5: Run CheckList on Hypothesis-Only Model

```bash
python3 checklist_nli.py \
  --model ./electra_hyp_10pct/trained_model \
  --model_name "ELECTRA-small (Hypothesis-Only)" \
  --output_dir checklist_hyp_10pct
```

**Expected:** Hypothesis-only should perform worse on many behavioral tests.

---

### Step 6: Train Robustified ELECTRA (Full Model)

**Two phases:**
- Phase 1: Train on full 43k examples, track forgettable examples
- Phase 2: Fine-tune on identified forgettable examples only

```bash
python3 robustify_with_forgettable.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --batch_size 16 \
  --num_epochs_phase1 2 \
  --num_epochs_phase2 3 \
  --forgettable_threshold 0.1 \
  --output_dir robustified_full_10pct
```

**Output files:**
- `robustified_full_10pct/robustified_model/` — improved model weights
- `robustified_full_10pct/forgettable_info.json` — stats on forgettable examples
- `robustified_full_10pct/metrics_matched.json`, `metrics_mismatched.json`

---

### Step 7: Run CheckList on Robustified Full Model

```bash
python3 checklist_nli.py \
  --model ./robustified_full_10pct/robustified_model \
  --model_name "ELECTRA-small (Robustified Full)" \
  --output_dir checklist_robustified_full_10pct
```

**Expected:** Improved robustness on behavioral tests due to focus on hard examples.

---

### Step 8: (Optional) Train & Test Robustified Hypothesis-Only

```bash
# Modify robustify_with_forgettable.py to use hypothesis-only input
python3 robustify_with_forgettable_hypothesis_only.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --output_dir robustified_hyp_10pct

# Test robustified hypothesis-only
python3 checklist_nli.py \
  --model ./robustified_hyp_10pct/robustified_model \
  --model_name "ELECTRA-small (Robustified Hypothesis-Only)" \
  --output_dir checklist_robustified_hyp_10pct
```

---

## Results Comparison Template

After running all steps, create a summary table:

| Model | Dev Matched | Dev Mismatched | Negation | Lexical | World Knowledge |
|-------|-------------|----------------|----------|---------|-----------------|
| **Baselines** | | | | | |
| Majority class | 33.3% | 33.3% | N/A | N/A | N/A |
| Random | 33.3% | 33.3% | N/A | N/A | N/A |
| Linear (full) | ~55% | ~55% | ~40% | ~50% | ~45% |
| **ELECTRA-small** | | | | | |
| Full model | 73% | 71% | 70% | 75% | 80% |
| Hypothesis-only | 65% | 63% | 50% | 60% | 40% |
| **Robustified** | | | | | |
| Full model | 71% | 69% | **80%** | **85%** | **90%** |
| Hypothesis-only | 63% | 61% | **65%** | **72%** | **50%** |

---

## Key Insights to Extract

### 1. Baseline Analysis
- How much better is ELECTRA vs. simple methods?
- Expected: ~40% improvement (33% → 73%)

### 2. Premise Contribution
- How much does premise help?
- Expected: ~8-10% from full vs. hypothesis-only

### 3. Behavioral Robustness
- Which linguistic capabilities are strong/weak?
- Example: Full model better on world knowledge, hypothesis-only better on word order

### 4. Robustification Impact
- Does forgettable example training improve robustness?
- Expected: CheckList accuracies should improve, especially on hard behavioral tests

---

## One-Liner All-in-One Script

Save as `run_all_analysis.sh`:

```bash
#!/bin/bash

echo "=== Step 1: Baselines ===" 
python3 simple_baselines.py --max_train_samples 43000 --max_eval_samples 1000 --output_dir baselines_10pct

echo ""
echo "=== Step 2: ELECTRA Full ===" 
python3 analysis_electra_nli.py --max_train_samples 43000 --max_eval_samples 1000 --output_dir electra_full_10pct

echo ""
echo "=== Step 3: ELECTRA Hypothesis-Only ===" 
python3 analysis_electra_hypothesis_only.py --max_train_samples 43000 --max_eval_samples 1000 --output_dir electra_hyp_10pct

echo ""
echo "=== Step 4: CheckList Full ===" 
python3 checklist_nli.py --model ./electra_full_10pct/trained_model --output_dir checklist_full_10pct

echo ""
echo "=== Step 5: CheckList Hypothesis-Only ===" 
python3 checklist_nli.py --model ./electra_hyp_10pct/trained_model --output_dir checklist_hyp_10pct

echo ""
echo "=== Step 6: Robustified Full ===" 
python3 robustify_with_forgettable.py --max_train_samples 43000 --max_eval_samples 1000 --output_dir robustified_full_10pct

echo ""
echo "=== Step 7: CheckList Robustified Full ===" 
python3 checklist_nli.py --model ./robustified_full_10pct/robustified_model --output_dir checklist_robustified_full_10pct

echo ""
echo "=== ANALYSIS COMPLETE ==="
echo "Compare results:"
echo "  - baselines_10pct/baselines_results.json"
echo "  - electra_full_10pct/metrics_*.json"
echo "  - electra_hyp_10pct/metrics_*.json"
echo "  - checklist_full_10pct/checklist_results.json"
echo "  - checklist_hyp_10pct/checklist_results.json"
echo "  - robustified_full_10pct/metrics_*.json"
echo "  - checklist_robustified_full_10pct/checklist_results.json"
```

Run with:
```bash
bash run_all_analysis.sh
```

---

## Directory Structure After Complete Analysis

```
fp-dataset-artifacts/
├── baselines_10pct/
│   └── baselines_results.json
├── electra_full_10pct/
│   ├── trained_model/
│   ├── metrics_matched.json
│   ├── metrics_mismatched.json
│   └── predictions_*.jsonl
├── electra_hyp_10pct/
│   ├── trained_model/
│   ├── metrics_matched.json
│   ├── metrics_mismatched.json
│   └── predictions_*.jsonl
├── checklist_full_10pct/
│   ├── checklist_results.json
│   └── test_cases.jsonl
├── checklist_hyp_10pct/
│   ├── checklist_results.json
│   └── test_cases.jsonl
├── robustified_full_10pct/
│   ├── robustified_model/
│   ├── forgettable_info.json
│   ├── metrics_matched.json
│   └── metrics_mismatched.json
└── checklist_robustified_full_10pct/
    ├── checklist_results.json
    └── test_cases.jsonl
```

---

## Expected Findings

**Baselines show:**
- Simple methods achieve ~33-55% accuracy
- Linear classifiers capture some patterns but lack deep understanding
- ELECTRA is a major step forward

**Full vs. Hypothesis-Only shows:**
- Premise is essential for NLI
- Hypothesis-only struggles with world knowledge
- Hypothesis-only excels at word order reasoning

**CheckList shows:**
- Behavioral strengths/weaknesses of each model
- Hypothesis-only is more robust to certain phenomena
- Robustification improves on hard examples

**Robustification shows:**
- Forgettable examples are 10-20% of data
- Fine-tuning on them improves OOD generalization
- CheckList accuracies improve by 5-15% on hard tasks
