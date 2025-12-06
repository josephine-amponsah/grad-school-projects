#!/bin/bash

# Complete NLI Analysis Pipeline
# Runs all steps in the correct order:
# 1. Simple baselines
# 2. ELECTRA-small full model
# 3. ELECTRA-small hypothesis-only
# 4. CheckList on full model
# 5. CheckList on hypothesis-only
# 6. Robustified ELECTRA (full model)
# 7. CheckList on robustified model

set -e  # Exit on any error

echo ""
echo "╔════════════════════════════════════════════════════════════════════════════════╗"
echo "║         NLI ANALYSIS PIPELINE: Complete Workflow on MultiNLI                   ║"
echo "║         (Using 10% of data for fast iteration)                                 ║"
echo "╚════════════════════════════════════════════════════════════════════════════════╝"
echo ""

STEP=1

# ============================================================================
# Step 1: Simple Baselines
# ============================================================================
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "STEP $STEP: Simple Baselines (Majority Class, Random, Linear Classifier)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
((STEP++))

python3 simple_baselines.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --output_dir baselines_10pct

echo ""
echo "✓ Baselines complete. Results in: baselines_10pct/"

# ============================================================================
# Step 2: ELECTRA-small Full Model
# ============================================================================
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "STEP $STEP: ELECTRA-small Full Model (Premise + Hypothesis)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
((STEP++))

python3 analysis_electra_nli.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --batch_size 16 \
  --num_epochs 2 \
  --output_dir electra_full_10pct

echo ""
echo "✓ Full ELECTRA model trained. Results in: electra_full_10pct/"

# ============================================================================
# Step 3: ELECTRA-small Hypothesis-Only
# ============================================================================
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "STEP $STEP: ELECTRA-small Hypothesis-Only (to show premise contribution)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
((STEP++))

python3 analysis_electra_hypothesis_only.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --batch_size 16 \
  --num_epochs 2 \
  --output_dir electra_hyp_10pct

echo ""
echo "✓ Hypothesis-only ELECTRA trained. Results in: electra_hyp_10pct/"
echo "  (Expected: ~5-10% lower accuracy than full model)"

# ============================================================================
# Step 4: CheckList on Full Model
# ============================================================================
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "STEP $STEP: Behavioral Testing (CheckList) - Full Model"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
((STEP++))

python3 checklist_nli.py \
  --model ./electra_full_10pct/trained_model \
  --model_name "ELECTRA-small (Full: premise+hypothesis)" \
  --output_dir checklist_full_10pct

echo ""
echo "✓ CheckList evaluation complete. Results in: checklist_full_10pct/"

# ============================================================================
# Step 5: CheckList on Hypothesis-Only Model
# ============================================================================
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "STEP $STEP: Behavioral Testing (CheckList) - Hypothesis-Only Model"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
((STEP++))

python3 checklist_nli.py \
  --model ./electra_hyp_10pct/trained_model \
  --model_name "ELECTRA-small (Hypothesis-Only)" \
  --output_dir checklist_hyp_10pct

echo ""
echo "✓ CheckList evaluation complete. Results in: checklist_hyp_10pct/"

# ============================================================================
# Step 6: Robustified ELECTRA (Full Model)
# ============================================================================
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "STEP $STEP: Robustified ELECTRA via Forgettable Examples (Phase 1 + Phase 2)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
((STEP++))

python3 robustify_with_forgettable.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --batch_size 16 \
  --num_epochs_phase1 2 \
  --num_epochs_phase2 3 \
  --forgettable_threshold 0.1 \
  --output_dir robustified_full_10pct

echo ""
echo "✓ Robustified model trained. Results in: robustified_full_10pct/"

# ============================================================================
# Step 7: CheckList on Robustified Model
# ============================================================================
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "STEP $STEP: Behavioral Testing (CheckList) - Robustified Model"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
((STEP++))

python3 checklist_nli.py \
  --model ./robustified_full_10pct/robustified_model \
  --model_name "ELECTRA-small (Robustified via Forgettable Examples)" \
  --output_dir checklist_robustified_full_10pct

echo ""
echo "✓ CheckList evaluation complete. Results in: checklist_robustified_full_10pct/"

# ============================================================================
# Summary
# ============================================================================
echo ""
echo "╔════════════════════════════════════════════════════════════════════════════════╗"
echo "║                       ✓ ANALYSIS PIPELINE COMPLETE                            ║"
echo "╚════════════════════════════════════════════════════════════════════════════════╝"
echo ""
echo "Key Results Directories:"
echo "  1. baselines_10pct/                    — Simple baseline accuracies"
echo "  2. electra_full_10pct/                 — Full ELECTRA model metrics"
echo "  3. electra_hyp_10pct/                  — Hypothesis-only ELECTRA metrics"
echo "  4. checklist_full_10pct/               — Full model behavioral tests"
echo "  5. checklist_hyp_10pct/                — Hypothesis-only behavioral tests"
echo "  6. robustified_full_10pct/             — Robustified model metrics"
echo "  7. checklist_robustified_full_10pct/   — Robustified model behavioral tests"
echo ""
echo "To Compare Results:"
echo "  • Accuracy progression: baselines → ELECTRA full → ELECTRA hyp → robustified"
echo "  • Premise contribution: full accuracy - hyp accuracy"
echo "  • Behavioral robustness: compare CheckList results across models"
echo "  • Robustification impact: robustified CheckList vs. full CheckList"
echo ""
echo "View individual results:"
echo "  cat baselines_10pct/baselines_results.json | jq '.matched.linear_classifier_full.accuracy'"
echo "  cat electra_full_10pct/metrics_matched.json | jq '.eval_accuracy'"
echo "  cat checklist_full_10pct/checklist_results.json | jq '.accuracy'"
echo ""
