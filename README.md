# fp-dataset-artifacts

Project by Kaj Bostrom, Jifan Chen, and Greg Durrett. Code by Kaj Bostrom and Jifan Chen.

## Overview

This repository contains code for analyzing Natural Language Inference (NLI) using multiple approaches:

1. **Full ELECTRA-small Model** (`analysis_electra_nli.py`): Fine-tunes ELECTRA-small on MultiNLI using both premise and hypothesis text.

2. **Hypothesis-Only ELECTRA-small** (`analysis_electra_hypothesis_only.py`): Fine-tunes ELECTRA-small using only hypothesis text (no premise). Enables controlled architecture comparison to isolate the contribution of premise information.

3. **Hypothesis-Only BiLSTM Baseline** (`hypothesis_only_baseline.py`): Implements Conneau et al. (2017) InferSent methodology with BiLSTM encoder and GloVe embeddings, using only hypothesis text (reproduces classic NLI baseline).

4. **CheckList Behavioral Tests** (`checklist_nli.py`): Behavioral testing framework for NLI models inspired by Ribeiro et al. (2020), testing linguistic capabilities beyond accuracy.

All models are trained and evaluated on the [MultiNLI dataset](https://cims.nyu.edu/~sbowman/multinli/).
Paper Submitted [NLU Optimization](https://github.com/josephine-amponsah/multi-nli-nlu-optimization/blob/main/NLU%20Optimization%20Paper.pdf).

---

## Getting Started

You'll need Python >= 3.8 to run the code in this repo.

First, clone the repository:

```bash
git clone git@github.com:gregdurrett/fp-dataset-artifacts.git
```

Then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### Optional: Download GloVe Embeddings

For the hypothesis-only baseline, pre-trained GloVe embeddings (300-dim, Common Crawl) are recommended:

```bash
wget https://nlp.stanford.edu/data/glove.840B.300d.zip
unzip glove.840B.300d.zip
```

If not provided, the script uses random initialization.

---

## Script 1: Full ELECTRA-small Model (`analysis_electra_nli.py`)

Fine-tunes ELECTRA-small on both premises and hypotheses from MultiNLI.

### Quick Start

```bash
python3 analysis_electra_nli.py \
  --num_epochs 3 \
  --batch_size 32 \
  --output_dir electra_results
```

### Key Arguments

- `--model`: HuggingFace model ID (default: `google/electra-small-discriminator`)
- `--num_epochs`: Training epochs (default: 3)
- `--batch_size`: Batch size (default: 32)
- `--max_length`: Max sequence length (default: 128)
- `--learning_rate`: Fine-tuning LR (default: 2e-5)
- `--output_dir`: Output directory (default: `electra_nli_eval`)
- `--seed`: Random seed (default: 42)

### Quick Test

```bash
python3 analysis_electra_nli.py \
  --max_train_samples 100 \
  --max_eval_samples 100 \
  --batch_size 16 \
  --output_dir test_electra
```

### Outputs

- `trained_model/`: Model and tokenizer weights
- `metrics_*.json`: Per-split metrics
- `predictions_*.jsonl`: Predictions with logits
- `summary.json`: Combined results and confusion matrices

---

## Script 2: Hypothesis-Only ELECTRA-small (`analysis_electra_hypothesis_only.py`)

Fine-tunes ELECTRA-small using **only hypothesis text** (no premise). This provides a controlled architecture comparison: both full and hypothesis-only models use the same ELECTRA-small architecture, but differ in input.

### Quick Start

```bash
python3 analysis_electra_hypothesis_only.py \
  --num_epochs 3 \
  --batch_size 32 \
  --output_dir electra_hypothesis_only_results
```

### Key Arguments

Same as full ELECTRA model (see above). Output structure is identical.

### Why This Variant?

- **Controlled comparison**: Same architecture (ELECTRA-small) as full model, different input (hypothesis only)
- **Isolates premise contribution**: Measures how much the premise helps vs. hypothesis alone
- **Direct baseline**: Architecture-matched alternative to BiLSTM hypothesis-only baseline

### Expected Results

- Typically lower accuracy than full model (premise information is useful for NLI)
- Shows the gap between hypothesis-only and full-context models
- Example: ~65-75% vs. ~80-85% for full model (dataset-dependent)

---

## Script 3: Hypothesis-Only BiLSTM Baseline (`hypothesis_only_baseline.py`)

Implements the methodology from **Conneau et al. (2017)** InferSent:

- **Encoder**: BiLSTM with max-pooling over hidden states
- **Input**: Hypothesis text only (extracted from dataset)
- **Embeddings**: 300-dim GloVe vectors (Common Crawl, 840B tokens)
- **Tokenizer**: NLTK word tokenizer
- **Optimization**: SGD with learning rate decay and early stopping
  - Initial LR: 0.1
  - Decay rate: 0.99 (when dev accuracy decreases)
  - Stop when LR < 1e-5

### Quick Start

```bash
python3 hypothesis_only_baseline.py \
  --hidden_size 2048 \
  --batch_size 64 \
  --num_epochs 20 \
  --glove_path glove.840B.300d.txt \
  --output_dir hypothesis_results
```

### Key Arguments

- `--glove_path`: Path to GloVe embeddings (optional; random init if not provided)
- `--hidden_size`: BiLSTM hidden size (default: 2048)
- `--batch_size`: Batch size (default: 64)
- `--num_epochs`: Max epochs (default: 20)
- `--learning_rate`: Initial SGD LR (default: 0.1)
- `--lr_decay`: LR decay factor (default: 0.99)
- `--early_stop_lr`: Stop threshold (default: 1e-5)
- `--output_dir`: Output directory (default: `hypothesis_only_results`)
- `--seed`: Random seed (default: 42)
- `--device`: `cuda` or `cpu` (auto-detects GPU)

### Quick Test (no GloVe, random embeddings)

```bash
python3 hypothesis_only_baseline.py \
  --hidden_size 512 \
  --batch_size 32 \
  --num_epochs 5 \
  --output_dir test_hypothesis
```

### Outputs

- `model.pt`: Trained model weights
- `training_log.json`: Loss/accuracy per epoch
- `results_*.json`: Per-split metrics with per-class precision/recall/F1
- `summary.json`: Combined results

---

## Script 4: CheckList Behavioral Tests (`checklist_nli.py`)

Implements behavioral testing for NLI models inspired by **Ribeiro et al. (2020)** CheckList. Tests specific linguistic capabilities beyond held-out accuracy.

### Quick Start

```bash
python3 checklist_nli.py \
  --model google/electra-small-discriminator \
  --output_dir checklist_results
```

### Test Categories

- **Negation**: Handling of negated premises/hypotheses
- **Lexical overlap**: Not over-relying on surface word matching
- **Word order**: Understanding that order changes meaning
- **Quantifiers**: Universal vs. existential quantifiers
- **Temporal**: Temporal relationships and tenses
- **World knowledge**: Common-sense facts
- **Compositional**: Compound and nested statements

### Output

- Console report with accuracy by capability
- `checklist_results.json`: Detailed results (per-capability accuracies, all test details)
- `test_cases.jsonl`: Generated test cases for reproducibility

### Usage Examples

Test pre-trained ELECTRA:
```bash
python3 checklist_nli.py --model google/electra-small-discriminator
```

Test fine-tuned model:
```bash
python3 checklist_nli.py --model ./electra_results/trained_model
```

For more details, see [CHECKLIST.md](CHECKLIST.md).

---

## Comparing All Approaches

Run all scripts to compare across architectures and input types:

```bash
# Full ELECTRA model (premise + hypothesis)
python3 analysis_electra_nli.py --num_epochs 3 --output_dir electra_full_results

# Hypothesis-only ELECTRA (same architecture, hypothesis input only)
python3 analysis_electra_hypothesis_only.py --num_epochs 3 --output_dir electra_hyp_results

# BiLSTM baseline (hypothesis-only, classic architecture)
python3 hypothesis_only_baseline.py --num_epochs 5 --output_dir bilstm_results

# CheckList behavioral tests on all models
python3 checklist_nli.py --model ./electra_full_results/trained_model --output_dir checklist_full
python3 checklist_nli.py --model ./electra_hyp_results/trained_model --output_dir checklist_hyp
```

### Expected Findings

| Model | Input | Architecture | Expected Accuracy |
|-------|-------|--------------|-------------------|
| Full ELECTRA | premise + hypothesis | ELECTRA-small | ~80-85% |
| ELECTRA hypothesis-only | hypothesis only | ELECTRA-small | ~65-75% |
| BiLSTM baseline | hypothesis only | BiLSTM + GloVe | ~55-70% |

**Key Insights**:
- **Full vs. ELECTRA hypothesis-only**: Shows premise contribution (controlled architecture comparison)
- **ELECTRA vs. BiLSTM hypothesis-only**: Shows architecture impact (both use hypothesis only)
- **Combined gap**: Demonstrates value of premise + better architecture

---

## Implementation Details

### Label Handling

Both scripts handle multiple label formats:
- Columns: `label` or `gold_label`
- Values: integer (0/1/2), string ("entailment"/"neutral"/"contradiction"), or `-` (unlabeled)
- Mapping: entailment → 0, neutral → 1, contradiction → 2
- Unlabeled examples are filtered before training

### Reproducibility

Set `--seed` for reproducibility:

```bash
python3 analysis_electra_nli.py --seed 42 ...
python3 hypothesis_only_baseline.py --seed 42 ...
```

### HuggingFace Cache

Models are cached in `~/.cache/huggingface/` by default. To use custom cache:

```bash
export HF_HOME=/path/to/cache
python3 analysis_electra_nli.py ...
```

---

## Original `run.py` Documentation

For the original `run.py` script, see below:

### Training and evaluating a model
To train an ELECTRA-small model on the SNLI natural language inference dataset, you can run the following command:

`python3 run.py --do_train --task nli --dataset snli --output_dir ./trained_model/`

Checkpoints will be written to sub-folders of the `trained_model` output directory.
To evaluate the final trained model on the SNLI dev set, you can use

`python3 run.py --do_eval --task nli --dataset snli --model ./trained_model/ --output_dir ./eval_output/`

To prevent `run.py` from trying to use a GPU for training, pass the argument `--no_cuda`.

To train/evaluate a question answering model on SQuAD instead, change `--task nli` and `--dataset snli` to `--task qa` and `--dataset squad`.

**Descriptions of other important arguments are available in the comments in `run.py`.**

Data and models will be automatically downloaded and cached in `~/.cache/huggingface/`.
To change the caching directory, you can modify the shell environment variable `HF_HOME` or `TRANSFORMERS_CACHE`.
For more details, see [this doc](https://huggingface.co/transformers/v4.0.1/installation.html#caching-models).

An ELECTRA-small based NLI model trained on SNLI for 3 epochs (e.g. with the command above) should achieve an accuracy of around 89%, depending on batch size.
An ELECTRA-small based QA model trained on SQuAD for 3 epochs should achieve around 78 exact match score and 86 F1 score.

### Working with datasets
This repo uses [Huggingface Datasets](https://huggingface.co/docs/datasets/) to load data.
The Dataset objects loaded by this module can be filtered and updated easily using the `Dataset.filter` and `Dataset.map` methods.
For more information on working with datasets loaded as HF Dataset objects, see [this page](https://huggingface.co/docs/datasets/process.html).

### Virtual environments
Python 3 supports virtual environments with the `venv` module. These will let you select a particular Python interpreter
to be the default (so that you can run it with `python`) and install libraries only for a particular project.
To set up a virtual environment, use the following command:

`python3 -m venv path/to/my_venv_dir`

This will set up a virtual environment in the target directory.
WARNING: This command overwrites the target directory, so choose a path that doesn't exist yet!

To activate your virtual environment (so that `python` redirects to the right version, and your virtual environment packages are active),
use this command:

`source my_venv_dir/bin/activate`

This command looks slightly different if you're not using `bash` on Linux. The [venv docs](https://docs.python.org/3/library/venv.html) have a list of alternate commands for different systems.

Once you've activated your virtual environment, you can use `pip` to install packages the way you normally would, but the installed
packages will stay in the virtual environment instead of your global Python installation. Only the virtual environment's Python
executable will be able to see these packages.

---

## References

**Conneau et al. (2017)**: InferSent: Supervised Learning of Universal Sentence Representations from Natural Language Inference Data
- ArXiv: https://arxiv.org/abs/1705.02364
- GitHub: https://github.com/facebookresearch/InferSent

**MultiNLI Dataset**: https://cims.nyu.edu/~sbowman/multinli/
