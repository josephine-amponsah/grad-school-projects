# Cartography Optimization Guide

This guide shows how to use the new optimization features in `cartography_electra.py` to improve the "both" (hard+ambiguous) variant performance.

## Quick Summary of Implemented Features

1. ✅ **Separate Phase 2 learning rate** - `--learning_rate_phase2`
2. ✅ **Hard/Ambiguous ratio balancing** - `--hard_ambiguous_ratio`
3. ✅ **Extended training** - `--num_epochs_phase2`
4. ✅ **Curriculum learning** - `--curriculum` with staged training

## 1. Adjust Phase 2 Learning Rate

Try lower learning rates for Phase 2 fine-tuning:

```bash
# Option A: Lower learning rate (5e-6)
python cartography_electra.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --phase2_subset both \
  --learning_rate_phase2 5e-6 \
  --num_epochs_phase2 2 \
  --output_dir cartography_both_lr5e6

# Option B: Even lower learning rate (3e-6)
python cartography_electra.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --phase2_subset both \
  --learning_rate_phase2 3e-6 \
  --num_epochs_phase2 3 \
  --output_dir cartography_both_lr3e6
```

**Rationale**: Ambiguous-only might work better because the combined set is too diverse for a single learning rate. Lower LR prevents catastrophic forgetting of ambiguous patterns when learning hard examples.

## 2. Balance Hard/Ambiguous Ratio

Control the proportion of ambiguous vs hard examples:

```bash
# Option A: 70% ambiguous, 30% hard
python cartography_electra.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --phase2_subset both \
  --hard_ambiguous_ratio 0.7 \
  --learning_rate_phase2 5e-6 \
  --num_epochs_phase2 2 \
  --output_dir cartography_both_ratio0.7

# Option B: 80% ambiguous, 20% hard
python cartography_electra.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --phase2_subset both \
  --hard_ambiguous_ratio 0.8 \
  --learning_rate_phase2 5e-6 \
  --num_epochs_phase2 2 \
  --output_dir cartography_both_ratio0.8

# Option C: 60% ambiguous, 40% hard
python cartography_electra.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --phase2_subset both \
  --hard_ambiguous_ratio 0.6 \
  --learning_rate_phase2 5e-6 \
  --num_epochs_phase2 2 \
  --output_dir cartography_both_ratio0.6
```

**Rationale**: If ambiguous examples contribute more to generalization, increasing their proportion while keeping some hard examples might improve performance.

## 3. Train Longer

Increase epochs to give the model more time to learn the diverse examples:

```bash
# 3 epochs instead of 1
python cartography_electra.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --phase2_subset both \
  --learning_rate_phase2 5e-6 \
  --num_epochs_phase2 3 \
  --output_dir cartography_both_3epochs

# 4 epochs with lower LR
python cartography_electra.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --phase2_subset both \
  --learning_rate_phase2 3e-6 \
  --num_epochs_phase2 4 \
  --output_dir cartography_both_4epochs
```

**Rationale**: More epochs allow the model to better integrate knowledge from both hard and ambiguous examples.

## 4. Curriculum Learning

Train on ambiguous examples first, then hard examples:

```bash
# Default: Split num_epochs_phase2 equally
python cartography_electra.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --phase2_subset both \
  --curriculum \
  --learning_rate_phase2 5e-6 \
  --num_epochs_phase2 4 \
  --output_dir cartography_both_curriculum

# Custom: 2 epochs ambiguous, 1 epoch hard
python cartography_electra.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --phase2_subset both \
  --curriculum \
  --curriculum_ambiguous_epochs 2 \
  --curriculum_hard_epochs 1 \
  --learning_rate_phase2 5e-6 \
  --output_dir cartography_both_curriculum_2_1

# Custom: 3 epochs ambiguous, 2 epochs hard
python cartography_electra.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --phase2_subset both \
  --curriculum \
  --curriculum_ambiguous_epochs 3 \
  --curriculum_hard_epochs 2 \
  --learning_rate_phase2 5e-6 \
  --output_dir cartography_both_curriculum_3_2
```

**Rationale**: Curriculum learning starts with easier patterns (ambiguous) to build a foundation, then tackles harder examples. This mimics the success of ambiguous-only by prioritizing those patterns while still exposing the model to hard examples.

## 5. Combined Strategies

Combine multiple optimizations for best results:

```bash
# Strategy 1: Curriculum + Ratio + Low LR
python cartography_electra.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --phase2_subset both \
  --curriculum \
  --curriculum_ambiguous_epochs 2 \
  --curriculum_hard_epochs 1 \
  --hard_ambiguous_ratio 0.7 \
  --learning_rate_phase2 5e-6 \
  --output_dir cartography_both_combined_v1

# Strategy 2: Long training + Ratio
python cartography_electra.py \
  --max_train_samples 43000 \
  --max_eval_samples 1000 \
  --phase2_subset both \
  --hard_ambiguous_ratio 0.75 \
  --learning_rate_phase2 3e-6 \
  --num_epochs_phase2 4 \
  --output_dir cartography_both_combined_v2
```

## Recommended Testing Order

1. **Start simple**: Test lower learning rates first (5e-6, 3e-6)
2. **Try ratios**: If LR alone doesn't help, try ratio=0.7 or 0.8
3. **Curriculum**: Test curriculum learning with default epochs
4. **Fine-tune**: Combine best approaches from above
5. **Compare**: Evaluate all variants and pick the best

## Checking Results

After each run, compare metrics:

```bash
# View matched dev results
cat cartography_both_lr5e6/metrics_matched.json

# Compare with ambiguous-only baseline
cat cartography_ambiguous_only/metrics_matched.json

# Look at training info
cat cartography_both_lr5e6/cartography_info.json
```

## Understanding the Data Distribution

Before optimizing, check your data:

```bash
# See how many hard vs ambiguous examples you have
cat cartography_ambiguous_only/cartography_info.json | grep "_count"
```

If there's a huge imbalance (e.g., 10x more ambiguous than hard), consider using `--hard_ambiguous_ratio` to prevent the smaller class from being drowned out.

## Troubleshooting

**If "both" still underperforms ambiguous-only:**
- Hard examples might be too noisy or mislabeled
- Try `--hard_ambiguous_ratio 0.9` to mostly keep ambiguous
- Use curriculum with more ambiguous epochs: `--curriculum_ambiguous_epochs 3 --curriculum_hard_epochs 1`

**If training is unstable:**
- Lower learning rate more aggressively (1e-6)
- Use curriculum learning to separate the stages
- Check if hard examples have very different characteristics

**If you want to analyze what's happening:**
- Check Phase 1 checkpoints to understand confidence trajectories
- Compare easy/hard/ambiguous counts across different threshold settings
- Try `--confidence_threshold 0.6` or `--variability_threshold 0.15` to adjust categories
