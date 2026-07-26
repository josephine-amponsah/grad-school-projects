# CheckList: Behavioral Testing for NLI Models

Implements behavioral testing inspired by **Ribeiro et al. (2020)** "Beyond Accuracy: Behavioral Testing of NLP models with CheckList".

This module provides a comprehensive suite of **linguistic capability tests** for NLI models, moving beyond held-out accuracy to expose critical behavioral failures.

## Overview

CheckList is a task-agnostic methodology for testing NLP models. Rather than only measuring accuracy on held-out test sets, it tests **specific linguistic capabilities** through targeted test suites:

- **Negation handling**: Can the model handle negated premises/hypotheses?
- **Lexical overlap**: Does the model rely too heavily on surface-level word matching?
- **Word order sensitivity**: Does the model understand that word order changes meaning?
- **Quantifier understanding**: Can the model distinguish universal vs. existential quantifiers?
- **Temporal reasoning**: Does the model understand temporal relationships?
- **World knowledge**: Can the model apply common-sense knowledge?
- **Compositional reasoning**: Can the model reason about compound statements?

## Installation

The script requires the same dependencies as the main analysis scripts:

```bash
pip install -r requirements.txt
```

## Usage

### Test Pre-trained ELECTRA-small

```bash
python3 checklist_nli.py \
  --model google/electra-small-discriminator \
  --model_name "ELECTRA-small (untrained)" \
  --output_dir checklist_electra_pretrained
```

### Test Fine-tuned ELECTRA Model

If you have a fine-tuned model from `analysis_electra_nli.py`:

```bash
python3 checklist_nli.py \
  --model ./electra_results/trained_model \
  --model_name "ELECTRA-small (fine-tuned on MultiNLI)" \
  --output_dir checklist_electra_finetuned
```

### Test Hypothesis-Only BiLSTM Baseline

```bash
python3 checklist_nli.py \
  --model ./hypothesis_results/model.pt \
  --model_name "BiLSTM (hypothesis-only)" \
  --output_dir checklist_bilstm
```

**Note**: For the BiLSTM model, you'll need to adapt the script or create a wrapper since the saved model is a PyTorch state dict, not a HuggingFace model.

## Quick Start

Run CheckList on the default pre-trained ELECTRA-small:

```bash
python3 checklist_nli.py
```

This will:
1. Load the pre-trained model
2. Generate ~50 test cases across 7 linguistic capabilities
3. Evaluate the model on each test
4. Print results to console
5. Save detailed results to `checklist_results/`

## Output

### Console Output

```
================================================================================
CheckList Results for google/electra-small-discriminator
================================================================================

Overall Accuracy: 72.3% (37/51)

--- Accuracy by Capability ---
  compositional_reasoning       : 66.7% (2/3)
  lexical_sensitivity           : 66.7% (2/3)
  negation_handling             : 60.0% (3/5)
  quantifier_understanding      : 66.7% (2/3)
  temporal_reasoning            : 66.7% (2/3)
  word_order_sensitivity        : 100.0% (3/3)
  world_knowledge               : 100.0% (3/3)

--- Accuracy by Test Type ---
  compositional                 : 66.7% (2/3)
  lexical_overlap               : 66.7% (2/3)
  negation                      : 60.0% (3/5)
  quantifier                    : 66.7% (2/3)
  temporal                      : 66.7% (2/3)
  word_order                    : 100.0% (3/3)
  world_knowledge               : 100.0% (3/3)

--- Failed Test Cases ---

  Failure 1 (negation_handling, negation):
    Premise:   A dog is running
    Hypothesis: A dog is not running
    Expected:  contradiction, Got: neutral
```

### Files Generated

- **`checklist_results.json`**: Summary results (accuracy by capability/test type, all test details)
- **`test_cases.jsonl`**: All generated test cases (one per line) for reproducibility and manual inspection

## Test Capabilities

Each test is tagged with a **capability** and **test type**:

| Capability | Description | Example |
|------------|-------------|---------|
| `negation_handling` | Understanding negation (not, no, don't) | "A dog is running" ⇏ "A dog is not running" |
| `lexical_sensitivity` | Not over-relying on surface patterns | "bank" as institution vs. river |
| `word_order_sensitivity` | Understanding order changes meaning | "dog chased cat" ≠ "cat chased dog" |
| `quantifier_understanding` | Universal vs. existential quantifiers | "All" vs. "Some" |
| `temporal_reasoning` | Temporal relationships (before, after, tense) | "walked yesterday" vs. "walks now" |
| `world_knowledge` | Common-sense facts | "penguin" cannot "fly" |
| `compositional_reasoning` | Compound/nested structures | Conjunctions, disjunctions, embeddings |

## Extending CheckList

Add custom test cases by subclassing `CheckListGenerator`:

```python
class MyCustomChecks(CheckListGenerator):
    @staticmethod
    def my_custom_tests() -> List[NLITestCase]:
        tests = []
        tests.append(NLITestCase(
            premise="Custom premise",
            hypothesis="Custom hypothesis",
            expected_label=0,  # entailment
            test_type="custom",
            capability="my_capability"
        ))
        return tests
    
    @classmethod
    def generate_all_tests(cls):
        all_tests = super().generate_all_tests()
        all_tests.extend(cls.my_custom_tests())
        return all_tests
```

Then pass your custom generator to the evaluator.

## Interpreting Results

### High Accuracy on All Capabilities
- Model is robust across different linguistic phenomena
- Good generalization

### Low Accuracy on Specific Capability
- Model may have systematic bias or failure mode
- E.g., low negation accuracy → model struggles with negation
- Indicates potential real-world failure scenarios

### Gaps Between Capabilities
- Differential robustness suggests model learns some patterns but not others
- Useful for prioritizing improvements

## Reference

**Ribeiro et al. (2020)**: Beyond Accuracy: Behavioral Testing of NLP models with CheckList
- ArXiv: https://arxiv.org/abs/2005.04118
- GitHub: https://github.com/marcotcr/checklist

## Comparing Models

Use the script to test multiple models and compare their CheckList scores:

```bash
# Test pre-trained ELECTRA
python3 checklist_nli.py --model google/electra-small-discriminator --output_dir results/pretrained

# Test fine-tuned ELECTRA
python3 checklist_nli.py --model ./trained_model --output_dir results/finetuned

# Compare results
python3 -c "
import json
with open('results/pretrained/checklist_results.json') as f:
    pre = json.load(f)
with open('results/finetuned/checklist_results.json') as f:
    ft = json.load(f)

print(f'Pre-trained overall: {pre[\"accuracy\"]:.1%}')
print(f'Fine-tuned overall: {ft[\"accuracy\"]:.1%}')
"
```

## Notes

- Test cases are relatively simple to ensure clear interpretation of failures
- Tests focus on binary phenomena (correct/incorrect) for clarity
- Not comprehensive; CheckList is meant to complement held-out evaluation, not replace it
- Test cases can be customized for domain-specific phenomena
- The script supports CPU and GPU inference (auto-detects)
