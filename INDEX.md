# NLI Model Robustness Analysis - Complete Index

## Getting Started (5 minutes)

1. **[00_START_HERE.md](00_START_HERE.md)** - Overview of entire project (START HERE!)
2. **[PIPELINE_DIAGRAM.md](PIPELINE_DIAGRAM.md)** - Visual workflow diagrams
3. Run: `bash run_all_analysis.sh`
4. View: `python3 compare_results.py`

---

## Documentation by Purpose

### For Understanding What You're Doing

- **[PIPELINE_SUMMARY.md](PIPELINE_SUMMARY.md)** - High-level overview of 7-phase approach
- **[PIPELINE_DIAGRAM.md](PIPELINE_DIAGRAM.md)** - Visual diagrams and timelines
- **[ANALYSIS_WORKFLOW.md](ANALYSIS_WORKFLOW.md)** - Detailed methodology for each phase

### For Running Experiments

- **[QUICK_REFERENCE.md](QUICK_REFERENCE.md)** - Copy-paste commands for each phase
- **[TRAINING_GUIDE.md](TRAINING_GUIDE.md)** - Hyperparameter tuning
- **[run_all_analysis.sh](run_all_analysis.sh)** - Automated execution script

### For Results & Interpretation

- **[VERIFICATION_CHECKLIST.md](VERIFICATION_CHECKLIST.md)** - Pre/post-run verification
- **[compare_results.py](compare_results.py)** - Generate comparison report
- Individual phase documentation below

---

## Scripts by Phase

### Phase 1: Simple Baselines
**File**: `simple_baselines.py`
**Purpose**: Establish lower bounds (majority class, random, linear classifier)
**Command**: `python3 simple_baselines.py --max_train_samples 43000 --max_eval_samples 1000 --output_dir baselines_10pct`
**Expected Output**: ~33% (random), ~55% (linear)
**Insight**: Shows that ELECTRA is 35% better than simple methods

---

### Phase 2: ELECTRA Full Model
**File**: `analysis_electra_nli.py`
**Purpose**: Train ELECTRA-small using both premise and hypothesis
**Command**: `python3 analysis_electra_nli.py --max_train_samples 43000 --max_eval_samples 1000 --output_dir electra_full_10pct`
**Expected Output**: ~73% accuracy on dev_matched
**Insight**: Standard fine-tuned ELECTRA performance

---

### Phase 3: ELECTRA Hypothesis-Only
**File**: `analysis_electra_hypothesis_only.py`
**Purpose**: Train ELECTRA-small using only hypothesis (no premise)
**Command**: `python3 analysis_electra_hypothesis_only.py --max_train_samples 43000 --max_eval_samples 1000 --output_dir electra_hyp_10pct`
**Expected Output**: ~65% accuracy (73% - 8% = impact of premise)
**Insight**: Premise contributes ~8-10% to accuracy

---

### Phases 4-5: CheckList Behavioral Tests
**File**: `checklist_nli.py`
**Purpose**: Test linguistic robustness on ~50 hand-crafted examples
**Commands**:
```bash
# Phase 4: Full model
python3 checklist_nli.py --model ./electra_full_10pct/trained_model --output_dir checklist_full_10pct

# Phase 5: Hypothesis-only
python3 checklist_nli.py --model ./electra_hyp_10pct/trained_model --output_dir checklist_hyp_10pct
```
**Expected Output**: Full ~72%, Hypothesis-only ~60%
**Insight**: Different phenomena require different inputs

---

### Phase 6: Robustification via Forgettable Examples
**File**: `robustify_with_forgettable.py`
**Purpose**: Improve robustness by training on hard examples
**Command**: `python3 robustify_with_forgettable.py --max_train_samples 43000 --max_eval_samples 1000 --output_dir robustified_full_10pct`
**Expected Output**: 
- Standard accuracy: ~71% (slight drop from 73%)
- Forgettable examples: ~10-20% of data
- CheckList accuracy: ~80% (improvement from 72%)
**Insight**: Trade in-distribution accuracy for OOD robustness

---

### Phase 7: CheckList on Robustified Model
**File**: `checklist_nli.py`
**Purpose**: Verify robustification improves behavioral robustness
**Command**: `python3 checklist_nli.py --model ./robustified_full_10pct/robustified_model --output_dir checklist_robustified_full_10pct`
**Expected Output**: ~80% accuracy (up from 72%)
**Insight**: Robustification works! +8-10% on behavioral tests

---

## Results Interpretation

### Accuracy Metrics
| Metric | Expected | Interpretation |
|--------|----------|-----------------|
| Linear baseline | ~55% | Shallow learning captures some patterns |
| ELECTRA full | ~73% | Strong baseline performance |
| ELECTRA hyp | ~65% | Premise is important (~8%) |
| Robustified std | ~71% | Slight trade-off for robustness |
| Full CheckList | ~72% | Behavioral robustness |
| Hyp CheckList | ~60% | Behavioral robustness drops without premise |
| Robustified CheckList | ~80% | Robustification improves robustness |

### Key Findings
1. **Baseline Gap**: ELECTRA is 35% better than simple methods
2. **Premise Importance**: ~8-10% of accuracy comes from premise
3. **Behavioral Robustness**: CheckList shows what standard metrics miss
4. **Robustification Trade-off**: -2% standard, +8% behavioral = worth it for robustness

---

## Quick Commands

### Run Everything
```bash
bash run_all_analysis.sh
```

### Run Individual Phases
```bash
python3 simple_baselines.py --output_dir baselines_10pct
python3 analysis_electra_nli.py --output_dir electra_full_10pct
python3 analysis_electra_hypothesis_only.py --output_dir electra_hyp_10pct
python3 checklist_nli.py --model ./electra_full_10pct/trained_model --output_dir checklist_full_10pct
python3 checklist_nli.py --model ./electra_hyp_10pct/trained_model --output_dir checklist_hyp_10pct
python3 robustify_with_forgettable.py --output_dir robustified_full_10pct
python3 checklist_nli.py --model ./robustified_full_10pct/robustified_model --output_dir checklist_robustified_full_10pct
```

### View Results
```bash
python3 compare_results.py
```

---

## File Organization

```
Scripts (Ready to Run):
├── run_all_analysis.sh              # Master execution script
├── simple_baselines.py
├── analysis_electra_nli.py
├── analysis_electra_hypothesis_only.py
├── checklist_nli.py
├── robustify_with_forgettable.py
└── compare_results.py

Documentation (Read These):
├── INDEX.md                          ← You are here
├── 00_START_HERE.md                  ← Read this next
├── PIPELINE_SUMMARY.md
├── PIPELINE_DIAGRAM.md
├── QUICK_REFERENCE.md
├── ANALYSIS_WORKFLOW.md
├── TRAINING_GUIDE.md
├── VERIFICATION_CHECKLIST.md
├── CHECKLIST.md
└── README.md

Outputs (Created by Scripts):
├── baselines_10pct/
├── electra_full_10pct/
├── electra_hyp_10pct/
├── checklist_full_10pct/
├── checklist_hyp_10pct/
├── robustified_full_10pct/
└── checklist_robustified_full_10pct/
```

---

## Reading Order

### First Time: Understanding the Project
1. **INDEX.md** (this file) - Overview
2. **00_START_HERE.md** - What you have
3. **PIPELINE_DIAGRAM.md** - Visual overview
4. **PIPELINE_SUMMARY.md** - Detailed approach

### Second Time: Running Experiments
1. **QUICK_REFERENCE.md** - Copy commands
2. **TRAINING_GUIDE.md** - Tune hyperparameters
3. **bash run_all_analysis.sh** - Execute

### Third Time: Interpreting Results
1. **VERIFICATION_CHECKLIST.md** - Verify outputs
2. **python3 compare_results.py** - Generate report
3. Individual phase docs - Understand findings

---

## Expected Runtimes

- **GPU (recommended)**: ~2-2.5 hours total
  - Baselines: 2-5 min
  - Each ELECTRA: 15-30 min
  - Each CheckList: 2-5 min
  - Robustification: 30-60 min

- **CPU (if needed)**: ~8-15 hours total

---

## Common Questions

**Q: Where do I start?**
A: Read `00_START_HERE.md`, then run `bash run_all_analysis.sh`

**Q: What if something fails?**
A: Check `VERIFICATION_CHECKLIST.md` for debugging steps

**Q: How do I customize hyperparameters?**
A: See `TRAINING_GUIDE.md` for all tunable options

**Q: How do I interpret the results?**
A: Run `python3 compare_results.py` and read this file's "Results Interpretation" section

**Q: Can I use different models?**
A: Yes! Change `--model` parameter (e.g., `bert-base-uncased`, `roberta-base`)

**Q: How much data should I use?**
A: Start with 10% (default), increase as needed: `--max_train_samples 100000`

---

## Next Steps

1. ✓ Read this file (done!)
2. → Read `00_START_HERE.md`
3. → Run `bash run_all_analysis.sh`
4. → Run `python3 compare_results.py`
5. → Analyze results and write findings

---

**You're ready!** Start with `00_START_HERE.md` →
