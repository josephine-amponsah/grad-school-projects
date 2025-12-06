# NLI Model Training & Evaluation Guide

Quick training with optimized hyperparameters to minimize runtime while maintaining reasonable accuracy.

## Quick Start (Copy-Paste Commands)

Run these commands sequentially in order:

### Step 1: Train Full ELECTRA Model (premise + hypothesis)

```bash
python3 analysis_electra_nli.py \
  --num_epochs 2 \
  --batch_size 16 \
  --output_dir electra_full_results
```

**Expected runtime**: ~20-30 minutes (on GPU) or 2-3 hours (on CPU)
**Output directory**: `electra_full_results/`
  - `trained_model/` — fine-tuned model weights
  - `metrics_matched.json`, `metrics_mismatched.json` — accuracy & loss
  - `predictions_*.jsonl` — per-example predictions with logits
  - `summary.json` — combined confusion matrices

### Step 2: Train Hypothesis-Only ELECTRA Model

```bash
python3 analysis_electra_hypothesis_only.py \
  --num_epochs 2 \
  --batch_size 16 \
  --output_dir electra_hyp_results
```

**Expected runtime**: ~20-30 minutes (on GPU) or 2-3 hours (on CPU)
**Output directory**: `electra_hyp_results/`
  - Same structure as Step 1

### Step 3: Run CheckList Behavioral Tests

After training both models, test their behavioral robustness:

#### 3a. Test Full ELECTRA

```bash
python3 checklist_nli.py \
  --model ./electra_full_results/trained_model \
  --model_name "ELECTRA-small (Full: premise+hypothesis)" \
  --output_dir checklist_full_results
```

**Expected runtime**: ~2-5 minutes

#### 3b. Test Hypothesis-Only ELECTRA

```bash
python3 checklist_nli.py \
  --model ./electra_hyp_results/trained_model \
  --model_name "ELECTRA-small (Hypothesis-only)" \
  --output_dir checklist_hyp_results
```

**Expected runtime**: ~2-5 minutes

#### 3c. (Optional) Test Pre-trained Model

For comparison, test the pre-trained (unfine-tuned) ELECTRA-small:

```bash
python3 checklist_nli.py \
  --model google/electra-small-discriminator \
  --model_name "ELECTRA-small (Pre-trained, no fine-tuning)" \
  --output_dir checklist_pretrained_results
```

---

## Default Hyperparameters (Optimized for Speed)

| Script | Parameter | Default | Rationale |
|--------|-----------|---------|-----------|
| Both ELECTRA | `--num_epochs` | 2 | 2 epochs is faster; 3+ for better accuracy |
| Both ELECTRA | `--batch_size` | 16 | Lower batch size reduces GPU memory; 32 if you have more GPU mem |
| Both ELECTRA | `--learning_rate` | 2e-5 | Standard for transformer fine-tuning |
| CheckList | N/A | ~50 test cases | Fast behavioral testing |

### For Better Accuracy (Slower Training)

If you want higher accuracy at the cost of longer training, increase epochs:

```bash
# Full ELECTRA with more epochs
python3 analysis_electra_nli.py \
  --num_epochs 3 \
  --batch_size 16 \
  --output_dir electra_full_results_3ep

# Hypothesis-only ELECTRA
python3 analysis_electra_hypothesis_only.py \
  --num_epochs 3 \
  --batch_size 16 \
  --output_dir electra_hyp_results_3ep
```

---

## Expected Results

### Accuracy (after 2 epochs)

| Model | Dev Matched | Dev Mismatched |
|-------|------------|----------------|
| Pre-trained ELECTRA-small | ~60-65% | ~60-65% |
| ELECTRA (full: 2 epochs) | ~70-75% | ~70-75% |
| ELECTRA (hyp-only: 2 epochs) | ~60-70% | ~60-70% |

**Key insight**: Premise contributes ~5-10% accuracy.

### CheckList Results (Example)

After training, CheckList will show accuracies by capability:

```
Overall Accuracy: 72.3% (37/51)

--- Accuracy by Capability ---
  negation_handling       : 60.0%
  lexical_sensitivity     : 66.7%
  word_order_sensitivity  : 100.0%
  quantifier_understanding: 66.7%
  temporal_reasoning      : 66.7%
  world_knowledge         : 100.0%
  compositional_reasoning : 66.7%
```

---

## Troubleshooting

### Out of Memory (OOM) Error

**Symptom**: `torch.cuda.OutOfMemoryError` or similar

**Solution**: Reduce batch size further:

```bash
python3 analysis_electra_nli.py \
  --num_epochs 2 \
  --batch_size 8 \
  --output_dir electra_full_results
```

### Slow on CPU

**Expected**: Training is slower on CPU (hours vs. tens of minutes on GPU)

**Option**: Use smaller dataset for testing:

```bash
python3 analysis_electra_nli.py \
  --num_epochs 2 \
  --batch_size 16 \
  --max_train_samples 10000 \
  --output_dir electra_small_test
```

### Model Download Failures

**Symptom**: `OSError` when downloading ELECTRA

**Solution**: Models are cached in `~/.cache/huggingface/`. If slow/failing:

```bash
# Set cache directory to local folder
export HF_HOME=/path/to/local/cache
python3 analysis_electra_nli.py ...
```

---

## Complete Workflow (All Commands)

Copy and paste this entire block to run everything sequentially:

```bash
#!/bin/bash

echo "=== Step 1: Train Full ELECTRA (premise + hypothesis) ==="
python3 analysis_electra_nli.py \
  --num_epochs 2 \
  --batch_size 16 \
  --output_dir electra_full_results

echo ""
echo "=== Step 2: Train Hypothesis-Only ELECTRA ==="
python3 analysis_electra_hypothesis_only.py \
  --num_epochs 2 \
  --batch_size 16 \
  --output_dir electra_hyp_results

echo ""
echo "=== Step 3a: CheckList - Full ELECTRA ==="
python3 checklist_nli.py \
  --model ./electra_full_results/trained_model \
  --model_name "ELECTRA-small (Full)" \
  --output_dir checklist_full_results

echo ""
echo "=== Step 3b: CheckList - Hypothesis-Only ELECTRA ==="
python3 checklist_nli.py \
  --model ./electra_hyp_results/trained_model \
  --model_name "ELECTRA-small (Hypothesis-only)" \
  --output_dir checklist_hyp_results

echo ""
echo "=== All training and evaluation complete! ==="
echo "Results saved in:"
echo "  - electra_full_results/"
echo "  - electra_hyp_results/"
echo "  - checklist_full_results/"
echo "  - checklist_hyp_results/"
```

Save this as `run_all.sh` and run:

```bash
bash run_all.sh
```

---

## Analyzing Results

After training, compare results:

```bash
# Compare model accuracies
echo "=== Accuracy Comparison ==="
echo "Full ELECTRA (dev_matched):"
python3 -c "import json; print(json.load(open('electra_full_results/metrics_matched.json'))['eval_accuracy'])"

echo "Hypothesis-only ELECTRA (dev_matched):"
python3 -c "import json; print(json.load(open('electra_hyp_results/metrics_matched.json'))['eval_accuracy'])"

# Compare CheckList results
echo ""
echo "=== CheckList Behavioral Performance ==="
echo "Full ELECTRA overall accuracy:"
python3 -c "import json; print(json.load(open('checklist_full_results/checklist_results.json'))['accuracy'])"

echo "Hypothesis-only ELECTRA overall accuracy:"
python3 -c "import json; print(json.load(open('checklist_hyp_results/checklist_results.json'))['accuracy'])"
```

---

## Next Steps

1. **Inspect confusion matrices**: Check `summary.json` files for per-class performance
2. **Analyze failed CheckList cases**: See which linguistic phenomena each model struggles with
3. **Fine-tune hyperparameters**: Adjust learning rate, batch size, epochs based on results
4. **Train hypothesis-only BiLSTM baseline** (optional): If you want to compare with classic InferSent

---

## Reference

- **ELECTRA-small**: 14M parameters, faster than base models
- **Batch size 16**: Good balance between speed and gradient quality
- **2 epochs**: Reasonable for demonstration; increase to 3+ for production
- **Hypothesis-only evaluation**: Shows how much premise helps NLI

For questions, refer to each script's `--help`:

```bash
python3 analysis_electra_nli.py --help
python3 analysis_electra_hypothesis_only.py --help
python3 checklist_nli.py --help
```
