# Analysis Pipeline - Checklist & Verification

## Pre-Run Verification

Before executing `bash run_all_analysis.sh`, verify:

- [ ] All Python scripts exist and compile:
  ```bash
  python3 -m py_compile simple_baselines.py
  python3 -m py_compile analysis_electra_nli.py
  python3 -m py_compile analysis_electra_hypothesis_only.py
  python3 -m py_compile checklist_nli.py
  python3 -m py_compile robustify_with_forgettable.py
  python3 -m py_compile compare_results.py
  ```

- [ ] MultiNLI dataset exists:
  ```bash
  ls /Users/josephine-school/Downloads/multinli_1.0/*.jsonl
  # Should show 3 files: train, dev_matched, dev_mismatched
  ```

- [ ] Run script is executable:
  ```bash
  ls -l run_all_analysis.sh | grep -q rwx && echo "✓ Executable"
  ```

- [ ] Required Python packages installed:
  ```bash
  python3 -c "import torch; print(f'PyTorch: {torch.__version__}')"
  python3 -c "import transformers; print(f'Transformers: {transformers.__version__}')"
  python3 -c "import datasets; print(f'Datasets: {datasets.__version__}')"
  python3 -c "import sklearn; print(f'Scikit-learn: {sklearn.__version__}')"
  ```

---

## During Execution

Monitor the pipeline progress:

```bash
# Watch as it runs (in a separate terminal)
watch "find . -name 'trained_model' -o -name '*results.json' | wc -l"

# Or check logs for specific phase
tail -f run_all_analysis.sh.log  # if you redirect output
```

### Expected Phase Progression

1. ✓ Baselines complete → `baselines_10pct/baselines_results.json` exists
2. ✓ Full ELECTRA training → `electra_full_10pct/trained_model/` exists
3. ✓ Hypothesis-only training → `electra_hyp_10pct/trained_model/` exists
4. ✓ CheckList full → `checklist_full_10pct/checklist_results.json` exists
5. ✓ CheckList hyp-only → `checklist_hyp_10pct/checklist_results.json` exists
6. ✓ Robustified training → `robustified_full_10pct/robustified_model/` exists
7. ✓ CheckList robustified → `checklist_robustified_full_10pct/checklist_results.json` exists

---

## Post-Run Verification

After `bash run_all_analysis.sh` completes, verify all outputs exist:

```bash
# Verify directory structure
./verify_outputs.sh  # (see below for script)
```

### Manual Verification Script

Save as `verify_outputs.sh`:

```bash
#!/bin/bash

echo "Verifying NLI Analysis Pipeline Outputs..."
echo ""

RESULTS_OK=0
RESULTS_MISSING=0

check_dir() {
    if [ -d "$1" ]; then
        echo "✓ $1 exists"
        ((RESULTS_OK++))
    else
        echo "✗ $1 MISSING"
        ((RESULTS_MISSING++))
    fi
}

check_file() {
    if [ -f "$1" ]; then
        echo "✓ $1 exists"
        ((RESULTS_OK++))
    else
        echo "✗ $1 MISSING"
        ((RESULTS_MISSING++))
    fi
}

echo "Phase 1: Baselines"
check_file "baselines_10pct/baselines_results.json"

echo ""
echo "Phase 2: ELECTRA Full"
check_dir "electra_full_10pct/trained_model"
check_file "electra_full_10pct/metrics_matched.json"
check_file "electra_full_10pct/metrics_mismatched.json"

echo ""
echo "Phase 3: ELECTRA Hypothesis-Only"
check_dir "electra_hyp_10pct/trained_model"
check_file "electra_hyp_10pct/metrics_matched.json"
check_file "electra_hyp_10pct/metrics_mismatched.json"

echo ""
echo "Phase 4: CheckList Full"
check_file "checklist_full_10pct/checklist_results.json"
check_file "checklist_full_10pct/test_cases.jsonl"

echo ""
echo "Phase 5: CheckList Hypothesis-Only"
check_file "checklist_hyp_10pct/checklist_results.json"
check_file "checklist_hyp_10pct/test_cases.jsonl"

echo ""
echo "Phase 6: Robustified"
check_dir "robustified_full_10pct/robustified_model"
check_file "robustified_full_10pct/metrics_matched.json"
check_file "robustified_full_10pct/metrics_mismatched.json"

echo ""
echo "Phase 7: CheckList Robustified"
check_file "checklist_robustified_full_10pct/checklist_results.json"

echo ""
echo "Summary: $RESULTS_OK files/dirs found, $RESULTS_MISSING missing"

if [ $RESULTS_MISSING -eq 0 ]; then
    echo "✓ All outputs present - pipeline completed successfully!"
    exit 0
else
    echo "✗ Some outputs missing - pipeline may have failed"
    exit 1
fi
```

Run verification:
```bash
chmod +x verify_outputs.sh
./verify_outputs.sh
```

---

## Results Inspection

After verification passes, inspect key results:

### 1. Check Baseline Performance

```bash
python3 << 'EOF'
import json

with open('baselines_10pct/baselines_results.json') as f:
    results = json.load(f)

print("Baseline Accuracies (Dev Matched):")
print(f"  Majority class: {results['matched']['majority_class']['accuracy']*100:.1f}%")
print(f"  Random:         {results['matched']['random']['accuracy']*100:.1f}%")
print(f"  Linear:         {results['matched']['linear_classifier_full']['accuracy']*100:.1f}%")
EOF
```

Expected: Majority & Random ~33%, Linear ~55%

### 2. Check ELECTRA Performance

```bash
python3 << 'EOF'
import json

with open('electra_full_10pct/metrics_matched.json') as f:
    full = json.load(f)

with open('electra_hyp_10pct/metrics_matched.json') as f:
    hyp = json.load(f)

print("ELECTRA Accuracies (Dev Matched):")
print(f"  Full model:     {full['eval_accuracy']*100:.1f}%")
print(f"  Hypothesis-only: {hyp['eval_accuracy']*100:.1f}%")
print(f"  Premise contribution: {(full['eval_accuracy']-hyp['eval_accuracy'])*100:.1f}%")
EOF
```

Expected: Full ~73%, Hyp ~65%, Difference ~8%

### 3. Check CheckList Results

```bash
python3 << 'EOF'
import json

with open('checklist_full_10pct/checklist_results.json') as f:
    full = json.load(f)

with open('checklist_hyp_10pct/checklist_results.json') as f:
    hyp = json.load(f)

with open('checklist_robustified_full_10pct/checklist_results.json') as f:
    robust = json.load(f)

print("CheckList Accuracies (50 Behavioral Tests):")
print(f"  Full model:     {full['accuracy']*100:.1f}%")
print(f"  Hypothesis-only: {hyp['accuracy']*100:.1f}%")
print(f"  Robustified:    {robust['accuracy']*100:.1f}%")
print(f"\nRobustification improvement: +{(robust['accuracy']-full['accuracy'])*100:.1f}%")
EOF
```

Expected: Full ~72%, Hyp ~60%, Robustified ~80%

### 4. Generate Full Comparison Report

```bash
python3 compare_results.py
```

---

## Common Issues & Solutions

### Issue: "MultiNLI files not found locally"

**Solution:**
```bash
# Check dataset location
ls -la /Users/josephine-school/Downloads/multinli_1.0/

# If missing, download or link:
mkdir -p /Users/josephine-school/Downloads/multinli_1.0
# (Then add files here)

# Or provide explicit path to scripts:
python3 analysis_electra_nli.py --data_dir /path/to/multinli_1.0 ...
```

### Issue: "CUDA out of memory"

**Solution:**
```bash
# Reduce batch size and samples temporarily
python3 analysis_electra_nli.py \
  --max_train_samples 20000 \
  --batch_size 8 \
  --output_dir electra_full_10pct_small
```

### Issue: "Training taking too long"

**Solution:**
```bash
# Reduce epochs
python3 analysis_electra_nli.py \
  --num_epochs 1 \
  --output_dir electra_full_quick_test

# Or check GPU usage:
# macOS:
python3 -c "import torch; print('Device:', torch.device('mps' if torch.backends.mps.is_available() else 'cpu'))"

# Linux:
nvidia-smi
```

### Issue: "CheckList results are empty"

**Solution:**
```bash
# Verify model files exist
ls -la electra_full_10pct/trained_model/

# Test CheckList directly
python3 checklist_nli.py \
  --model electra_full_10pct/trained_model \
  --output_dir checklist_test_debug \
  --max_test_cases 5  # Use fewer cases for debugging
```

---

## Performance Expectations

### Accuracy Range

| Model | Dev Matched | Dev Mismatched |
|-------|------------|----------------|
| Linear Baseline | 50-60% | 50-60% |
| ELECTRA Full | 70-75% | 68-72% |
| ELECTRA Hyp-only | 62-68% | 60-66% |
| Robustified | 69-72% | 67-70% |

*Note: Slight variance expected due to randomness and dataset splits*

### CheckList Accuracy Range

| Model | CheckList |
|-------|-----------|
| Linear Baseline | 40-50% |
| ELECTRA Full | 70-75% |
| ELECTRA Hyp-only | 55-65% |
| Robustified | 78-85% |

### Runtime Estimates (GPU)

| Phase | Time |
|-------|------|
| Baselines | 2-5 min |
| ELECTRA (each) | 15-30 min |
| CheckList (each) | 2-5 min |
| Robustified | 30-60 min |
| **Total** | ~2-2.5 hours |

---

## Success Criteria

Pipeline is successful if:

✓ All 7 phases complete without errors  
✓ All output directories created  
✓ Accuracies in expected ranges  
✓ Robustified CheckList > Full CheckList  
✓ compare_results.py runs and generates report  

---

## Next Steps After Success

1. **Review Results**: Read `compare_results.py` output
2. **Analyze Findings**: Compare against expected ranges
3. **Generate Report**: Create tables and plots
4. **Document Insights**: Write up key findings
5. **Extend Analysis**: Try different hyperparameters or models

---

## Questions?

Refer to:
- `PIPELINE_SUMMARY.md` - Overall workflow
- `QUICK_REFERENCE.md` - Quick commands
- `ANALYSIS_WORKFLOW.md` - Detailed methodology
- Individual script `--help`: `python3 analysis_electra_nli.py --help`
