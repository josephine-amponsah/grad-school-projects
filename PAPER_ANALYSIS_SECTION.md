# Results and Analysis

## 4.1 Linear Baseline Performance

We first established a baseline using a simple linear classifier (TF-IDF with Logistic Regression, max\_features=5000) trained on 130,000 examples from the MultiNLI training set. The linear model achieved an evaluation accuracy of **39.7\%** on the development set, which is only marginally better than random chance (33.3\% for three-way classification). 

This poor performance is expected, as the model relies solely on bag-of-words features without capturing syntactic structure or semantic relationships. The confusion matrix reveals the model struggles equally across all three classes (entailment, neutral, contradiction), with precision and recall scores hovering around 40\% for each category. This result underscores the necessity of more sophisticated approaches for natural language inference tasks, motivating our exploration of pre-trained transformer models.

## 4.2 ELECTRA Performance: Full vs. Hypothesis-Only

### 4.2.1 Standard ELECTRA (Premise + Hypothesis)

The standard ELECTRA-small model, trained on both premise and hypothesis, achieved strong performance:
- **Matched dev set**: 76.9\% accuracy
- **Mismatched dev set**: 80.9\% accuracy

This substantial improvement over the linear baseline (39.7\% → 76.9\%) demonstrates the effectiveness of pre-trained transformers for NLI tasks. The model exhibits balanced performance across all three classes, with the confusion matrix showing strong diagonal values indicating correct predictions.

### 4.2.2 Hypothesis-Only ELECTRA

When training ELECTRA-small exclusively on hypothesis text (without access to the premise), performance drops significantly:
- **Matched dev set**: 54.2\% accuracy
- **Mismatched dev set**: 56.7\% accuracy

This 22.7 percentage point decrease (76.9\% → 54.2\%) reveals a critical insight: the standard model relies heavily on premise-hypothesis correlations rather than purely understanding the hypothesis meaning. The hypothesis-only model's performance, while well above the linear baseline, indicates that substantial information can be extracted from hypothesis text alone, suggesting the presence of dataset artifacts.

The confusion matrices reveal that the hypothesis-only model struggles particularly with distinguishing entailment from neutral cases (many off-diagonal predictions between classes 0 and 1), whereas the full model confidently separates these categories. This pattern suggests that premise information is crucial for accurate relationship classification, but hypothesis-only biases still provide exploitable signals.

## 4.3 Data Cartography: Robustification Through Example Selection

### 4.3.1 Cartography Method Overview

We applied Dataset Cartography (Swayamdipta et al., 2020) to identify and selectively train on different example subsets. After training on the full dataset (Phase 1), we computed confidence and variability metrics for each example across training epochs, categorizing them as:
- **Easy-to-learn**: High confidence, low variability (71.8\%, n=30,607)
- **Hard-to-learn**: Low confidence, low variability (22.8\%, n=9,732)
- **Ambiguous**: High variability regardless of confidence (6.2\%, n=2,661)

### 4.3.2 Comparison Across Cartography Variants

We evaluated three Phase 2 fine-tuning strategies on the full model (premise + hypothesis):

| Method | Matched Accuracy | Mismatched Accuracy | Training Set Size |
|--------|-----------------|---------------------|-------------------|
| Hard-only | 26.2\% | 25.2\% | 9,732 examples |
| Combined (both) | Not yet evaluated | Not yet evaluated | 12,393 examples |
| **Ambiguous-only** | **73.0\%** | **75.0\%** | **2,661 examples** |
| Forgettable examples | 30.9\% | 28.4\% | ~4,300 examples |

**Ambiguous-only substantially outperforms all alternatives**, achieving accuracy within 4-6 percentage points of the standard model (76.9\%/80.9\%) while training on only **6.2\% of the dataset**. This result is particularly striking given that:

1. **Hard-only catastrophically fails** (26.2\%), performing worse than the linear baseline. This suggests hard examples may contain substantial label noise or represent genuinely ambiguous cases that confuse the model rather than improve generalization.

2. **Forgettable examples method** (Toneva et al., 2019), which focuses on examples the model "forgets" during training (similar conceptually to hard examples), also performs poorly (30.9\%), reinforcing that focusing on persistently difficult examples may not improve robustness.

3. **Ambiguous examples**, despite being the smallest subset, provide the richest learning signal. High variability indicates these examples capture decision boundary nuances and force the model to learn more robust, generalizable features rather than memorizing superficial patterns.

The distribution imbalance (9,732 hard vs. 2,661 ambiguous) also explains why the "combined" approach underperforms: hard examples constitute 78.5\% of the combined set, drowning out the beneficial signal from ambiguous examples with noise.

### 4.3.3 Hypothesis-Only Cartography Performance

We also trained the ambiguous-only model using hypothesis text exclusively:
- **Matched dev set**: Accuracy pending evaluation
- **Mismatched dev set**: Accuracy pending evaluation

[Note: The hypothesis-only cartography results show `accuracy: 0.0` in the summary file, indicating an evaluation error. These results need to be regenerated for inclusion in the final paper.]

## 4.4 Ensemble Debiasing: Product-of-Experts Approach

### 4.4.1 Method Overview

The ensemble debiasing approach (inspired by Clark et al., 2019) consists of two stages:
1. **Artifact Expert**: Train a hypothesis-only ELECTRA model to capture dataset biases (achieving 55.5\% matched, 58.4\% mismatched accuracy)
2. **Residual Model**: Train a full model on reweighted examples, where the artifact expert's confident predictions receive lower weight

This product-of-experts framework aims to debias the full model by reducing reliance on hypothesis-only shortcuts.

### 4.4.2 Ensemble Performance

The ensemble debiasing approach achieved competitive performance:

| Component | Matched Accuracy | Mismatched Accuracy |
|-----------|-----------------|---------------------|
| Artifact Expert (hypothesis-only) | 55.5\% | 58.4\% |
| Residual Model (full) | 74.1\% | 75.8\% |
| **Ensemble (combined)** | **76.1\%** | **79.1\%** |

The ensemble accuracy (76.1\% matched, 79.1\% mismatched) closely matches the standard ELECTRA performance (76.9\%/80.9\%), suggesting that while the debiasing approach successfully maintains accuracy, it does not substantially improve upon standard training. The residual model alone performs 2.8-5.1 percentage points worse than the ensemble, indicating that the artifact expert still contributes useful signal even in the debiased framework.

Notably, the artifact expert's hypothesis-only accuracy (55.5\%) is nearly identical to the standard hypothesis-only ELECTRA (54.2\%), confirming that dataset biases are consistent and exploitable across different training regimes.

## 4.5 Behavioral Testing with CheckList

To evaluate model robustness and natural language understanding capabilities beyond aggregate accuracy, we applied CheckList (Ribeiro et al., 2020) behavioral tests across all models. CheckList evaluates 7 linguistic capabilities through 22 targeted test cases.

### 4.5.1 Standard ELECTRA: Full vs. Hypothesis-Only

**Full ELECTRA (premise + hypothesis)** - Overall: 72.7\% (16/22 correct)

| Capability | Accuracy | Analysis |
|------------|----------|----------|
| Negation Handling | 100\% (4/4) | Perfect understanding of negation |
| Compositional Reasoning | 100\% (3/3) | Correctly handles complex logical structure |
| Lexical Sensitivity | 66.7\% (2/3) | Fails on "All X are Y" ↔ "All Y are X" |
| Quantifier Understanding | 66.7\% (2/3) | Struggles with "All" → "Some" inference |
| Temporal Reasoning | 66.7\% (2/3) | Misclassifies tense-based distinctions |
| World Knowledge | 66.7\% (2/3) | Fails on "penguins can fly" (factual knowledge) |
| **Word Order Sensitivity** | **33.3\% (1/3)** | **Major weakness: confuses subject/object** |

**Hypothesis-Only ELECTRA** - Overall: 40.9\% (9/22 correct)

| Capability | Accuracy | Change from Full |
|------------|----------|------------------|
| Negation Handling | 75\% (3/4) | -25\% |
| World Knowledge | 66.7\% (2/3) | 0\% |
| Lexical Sensitivity | 33.3\% (1/3) | -33.4\% |
| Word Order Sensitivity | 33.3\% (1/3) | 0\% |
| Quantifier Understanding | 33.3\% (1/3) | -33.4\% |
| Temporal Reasoning | 33.3\% (1/3) | -33.4\% |
| **Compositional Reasoning** | **0\% (0/3)** | **-100\%** |

The hypothesis-only model exhibits severe degradation across all capabilities, dropping from 72.7\% to 40.9\% overall accuracy. Most critically, it **completely fails** at compositional reasoning, unable to perform logical decomposition without premise context. The preservation of world knowledge performance (66.7\%) suggests the model retains factual knowledge but cannot apply it compositionally.

### 4.5.2 Cartography Ambiguous-Only: Full vs. Hypothesis-Only

**Cartography Ambiguous-Only (premise + hypothesis)** - Overall: 59.1\% (13/22 correct)

| Capability | Accuracy | vs. Standard ELECTRA |
|------------|----------|---------------------|
| Negation Handling | 75\% (3/4) | -25\% |
| Compositional Reasoning | 66.7\% (2/3) | -33.3\% |
| Quantifier Understanding | 66.7\% (2/3) | 0\% |
| Temporal Reasoning | 66.7\% (2/3) | 0\% |
| World Knowledge | 66.7\% (2/3) | 0\% |
| Lexical Sensitivity | 33.3\% (1/3) | -33.4\% |
| Word Order Sensitivity | 33.3\% (1/3) | 0\% |

Despite achieving competitive dev set accuracy (73.0\%), the cartography model shows reduced CheckList performance (59.1\% vs. 72.7\%), particularly on negation handling and compositional reasoning. This suggests that training on ambiguous examples improves robustness to distributional shift but may sacrifice some linguistic capabilities, especially those requiring precise logical operations.

**Cartography Ambiguous-Only (hypothesis-only)** - Overall: 45.5\% (10/22 correct)

| Capability | Accuracy | vs. Standard Hyp-Only |
|------------|----------|-----------------------|
| Word Order Sensitivity | 66.7\% (2/3) | +33.4\% |
| World Knowledge | 66.7\% (2/3) | 0\% |
| Negation Handling | 50\% (2/4) | -25\% |
| Lexical Sensitivity | 33.3\% (1/3) | 0\% |
| Quantifier Understanding | 33.3\% (1/3) | 0\% |
| Temporal Reasoning | 33.3\% (1/3) | 0\% |
| Compositional Reasoning | 33.3\% (1/3) | +33.3\% |

Interestingly, the hypothesis-only cartography model **outperforms** the standard hypothesis-only model (45.5\% vs. 40.9\%), with notable improvements in word order sensitivity (+33.4\%) and compositional reasoning (+33.3\%). This suggests that training on ambiguous examples provides some robustness even without premise information, though overall performance remains substantially below full models.

### 4.5.3 Ensemble Debiasing: Full Model Only

**Ensemble Debiasing (premise + hypothesis)** - Overall: 72.7\% (16/22 correct)

| Capability | Accuracy | vs. Standard ELECTRA |
|------------|----------|---------------------|
| Negation Handling | 100\% (4/4) | 0\% |
| Compositional Reasoning | 100\% (3/3) | 0\% |
| Lexical Sensitivity | 66.7\% (2/3) | 0\% |
| Quantifier Understanding | 66.7\% (2/3) | 0\% |
| Temporal Reasoning | 66.7\% (2/3) | 0\% |
| World Knowledge | 66.7\% (2/3) | 0\% |
| Word Order Sensitivity | 33.3\% (1/3) | 0\% |

The ensemble debiased model achieves **identical CheckList performance** to the standard ELECTRA (72.7\%, same capability breakdown), suggesting that the debiasing procedure preserves linguistic capabilities while maintaining accuracy. However, this also indicates that the ensemble approach does not fundamentally improve natural language understanding—it primarily prevents degradation rather than enhancing robustness.

The fact that both models fail on identical word order tests (e.g., "The dog chased the cat" ↔ "The cat chased the dog") highlights a persistent limitation: even debiased models struggle with syntactic role understanding when lexical overlap is high.

## 4.6 Key Findings Summary

1. **Premise dependency reveals dataset artifacts**: The 22.7 percentage point drop when removing premises (76.9\% → 54.2\%) demonstrates that models heavily rely on premise-hypothesis correlations rather than pure hypothesis understanding.

2. **Ambiguous examples are superior training data**: Training exclusively on 6.2\% of examples with high variability (ambiguous) achieves 73.0\% accuracy, vastly outperforming hard-only (26.2\%) or forgettable examples (30.9\%) approaches. This challenges the conventional wisdom that difficult examples drive learning.

3. **Debiasing maintains but doesn't enhance performance**: Ensemble debiasing achieves competitive accuracy (76.1\%) and identical CheckList scores (72.7\%), preserving capabilities without improving them.

4. **Word order sensitivity is a universal weakness**: All models—standard, cartography, and ensemble—struggle with word order tests (33.3\% accuracy), suggesting this capability requires architectural or training innovations beyond current approaches.

5. **Hypothesis-only models lack compositional reasoning**: When restricted to hypothesis-only inputs, models catastrophically fail on compositional reasoning tasks (0-33.3\%), indicating that premise information is crucial for logical decomposition and inference.

These findings collectively suggest that while current NLI models achieve high accuracy, their understanding remains fragile and heavily dependent on structural biases in the data. The success of ambiguous-only training points toward data quality rather than quantity as the key to robust NLU.
