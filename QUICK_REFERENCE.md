# NLI Model Analysis Pipeline - Quick Reference

## What We're Doing

Comprehensive analysis of ELECTRA-small's NLI capabilities on MultiNLI with focus on:
1. **Baselines** - Simple methods to establish lower bounds
2. **Full vs. Hypothesis-Only** - Understanding premise contribution
3. **Behavioral Robustness** - CheckList linguistic tests
4. **Robustification** - Improving model via forgettable examples

---

## Quick Start

### Run Everything (Recommended)

```bash
bash run_all_analysis.sh
```

This automatically runs all 7 steps in sequence.

### Or Run Steps Individually

```bash
# Step 1: Baselines
python3 simple_baselines.py --max_train_samples 43000 --max_eval_samples 1000 --output_dir baselines_10pct

# Step 2: Full ELECTRA
python3 analysis_electra_nli.py --max_train_samples 43000 --max_eval_samples 1000 --output_dir electra_full_10pct

# Step 3: Hypothesis-Only ELECTRA
python3 analysis_electra_hypothesis_only.py --max_train_samples 43000 --max_eval_samples 1000 --output_dir electra_hyp_10pct

# Step 4: CheckList Full
python3 checklist_nli.py --model ./electra_full_10pct/trained_model --output_dir checklist_full_10pct

# Step 5: CheckList Hypothesis-Only
python3 checklist_nli.py --model ./electra_hyp_10pct/trained_model --output_dir checklist_hyp_10pct

# Step 6: Robustified Model
python3 robustify_with_forgettable.py --max_train_samples 43000 --max_eval_samples 1000 --output_dir robustified_full_10pct

# Step 7: CheckList Robustified
python3 checklist_nli.py --model ./robustified_full_10pct/robustified_model --output_dir checklist_robustified_full_10pct
```

---

## Expected Results

| Phase | Model | Expected Accuracy | Purpose |
|-------|-------|------------------|---------|
| **1** | Majority class | ~33% | Baseline (random 3-class) |
| **1** | Random | ~33% | Baseline |
| **1** | Linear classifier | ~55% | Shallow learning |
| **2** | ELECTRA full | ~73% | Main model |
| **2** | ELECTRA hyp-only | ~65% | Shows premise helps ~8% |
| **3** | Full CheckList | ~72% | Behavioral robustness |
| **3** | Hyp-only CheckList | ~60% | Worse on world knowledge |
| **4** | Robustified full | ~71% | Slight drop in accuracy... |
| **4** | Robustified CheckList | **~80%** | ...but much better robustness! |

---

## Key Comparisons to Make

### 1. Baseline vs. ELECTRA
```bash
# Baseline accuracy
cat baselines_10pct/baselines_results.json | jq '.matched.linear_classifier_full.accuracy'

# ELECTRA accuracy
cat electra_full_10pct/metrics_matched.json | jq '.eval_accuracy'

# Improvement
python3 -c "baseline=0.55; electra=0.73; print(f'ELECTRA is {100*(electra-baseline)/baseline:.0f}% better')"
```

**Expected:** ~35% improvement (55% → 73%)

### 2. Premise Contribution
```bash
# Full model
full=$(cat electra_full_10pct/metrics_matched.json | jq '.eval_accuracy')

# Hypothesis-only
hyp=$(cat electra_hyp_10pct/metrics_matched.json | jq '.eval_accuracy')

# Difference
python3 -c "print(f'Premise contributes {100*($full-$hyp):.1f}% to accuracy')"
```

**Expected:** ~8-10% (73% → 65%)

### 3. Behavioral Robustness
```bash
# Full model CheckList
cat checklist_full_10pct/checklist_results.json | jq '.accuracy'

# Hypothesis-only CheckList
cat checklist_hyp_10pct/checklist_results.json | jq '.accuracy'

# Per-capability breakdown
cat checklist_full_10pct/checklist_results.json | jq '.per_capability_accuracy'
```

**Expected:** Full model better on world knowledge, word order similar

### 4. Robustification Impact
```bash
# Standard full model CheckList accuracy
full_checklist=$(cat checklist_full_10pct/checklist_results.json | jq '.accuracy')

# Robustified model CheckList accuracy
robust_checklist=$(cat checklist_robustified_full_10pct/checklist_results.json | jq '.accuracy')

# Improvement on hard examples
python3 -c "print(f'Robustification improves CheckList by {100*($robust_checklist-$full_checklist):.1f}%')"
```

**Expected:** +5-15% on behavioral tests despite slight decrease in standard accuracy

---

## Output Files

After running all steps:

```
baselines_10pct/
├── baselines_results.json          # Baseline accuracies & confusion matrices

electra_full_10pct/
├── trained_model/                  # Model weights
├── metrics_matched.json            # Dev matched results
├── metrics_mismatched.json         # Dev mismatched results
└── predictions_matched.jsonl       # Per-example predictions

electra_hyp_10pct/
├── trained_model/
├── metrics_matched.json
├── metrics_mismatched.json
└── predictions_matched.jsonl

checklist_full_10pct/
├── checklist_results.json          # Per-capability accuracies
├── test_cases.jsonl                # All 50 behavioral test cases
└── summary.txt                     # Human-readable summary

checklist_hyp_10pct/
├── checklist_results.json
├── test_cases.jsonl
└── summary.txt

robustified_full_10pct/
├── robustified_model/              # Improved model weights
├── forgettable_info.json           # Stats on forgettable examples (10-20% of data)
├── metrics_matched.json
└── metrics_mismatched.json

checklist_robustified_full_10pct/
├── checklist_results.json          # Should show improvement in robustness
├── test_cases.jsonl
└── summary.txt
```

---

## Understanding the Analysis

### Phase 1: Simple Baselines
- **Why:** Establish a lower bound - how well can simple methods do?
- **Expected:** Majority class and random are ~33%, linear classifier ~55%
- **Insight:** If ELECTRA isn't much better than linear, something is wrong

### Phase 2: ELECTRA Full Model
- **Why:** This is our main model - both premise and hypothesis
- **Expected:** ~73% on dev_matched, ~71% on dev_mismatched
- **Insight:** Standard fine-tuned ELECTRA performance

### Phase 3: Hypothesis-Only ELECTRA
- **Why:** Isolate premise's contribution by removing it
- **Expected:** ~8-10% drop (65% instead of 73%)
- **Insight:** Premise is important but hypothesis carries signal

### Phase 4-5: CheckList Behavioral Tests
- **Why:** Accuracy doesn't tell the whole story - behavioral tests probe specific capabilities
- **Expected:** Full model strong on world knowledge, both models ~70% on negation
- **Insight:** Different models have different strength profiles

### Phase 6-7: Robustified Model
- **Why:** Train on harder examples (forgettable ones) for better generalization
- **Expected:** Slight accuracy drop (71% instead of 73%), but much better on CheckList (80%)
- **Insight:** Trading in-distribution accuracy for out-of-distribution robustness

---

## Paper References

1. **Simple Baselines**: Standard NLP evaluation practice
2. **Hypothesis-Only**: Shows premise contribution, similar to Conneau et al. (2017)
3. **CheckList**: Ribeiro et al. (2020) - Behavioral testing beyond accuracy
4. **Forgettable Examples**: Toneva et al. (2019) - Robustness via minority examples

---

## Troubleshooting

### Script takes too long?
- Already using 10% of data (43k train, 1k eval)
- Can reduce further: `--max_train_samples 10000 --max_eval_samples 500`
- Or increase `--num_epochs` values to see faster convergence

### Out of memory?
- Reduce `--batch_size` to 8
- Reduce `--max_train_samples` to 20000

### Model not improving?
- Check that model is actually training (should see loss decrease)
- Increase `--num_epochs` from 2 to 3
- Check device: GPU vs. CPU (check for "device: cuda" or "device: mps" in output)

---

## Next Steps After Analysis

1. **Interpret results**: Which model is best for which task?
2. **Generate report**: Create comparison table and plots
3. **Extend analysis**: Try other baselines (SVM, RandomForest, BERT)
4. **Optimize robustification**: Experiment with different forgettable thresholds
5. **Production deployment**: Use best model (likely robustified) for inference

---

For detailed methodology, see:
- `ANALYSIS_WORKFLOW.md` - Complete step-by-step guide
- `TRAINING_GUIDE.md` - Hyperparameter tuning
- `CHECKLIST.md` - Behavioral testing details
- `README.md` - Architecture and setup
