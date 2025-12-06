#!/usr/bin/env python3
"""
CheckList: Behavioral Testing for NLI Models
Inspired by Ribeiro et al. (2020)

This module implements linguistic capability tests for NLI models across multiple dimensions:
- Negation handling
- Lexical overlap / surface patterns
- Word order sensitivity
- Syntactic structure understanding
- World knowledge
- Numerical reasoning
- Temporal reasoning
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict, Tuple
import numpy as np

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class NLITestCase:
    """Represents a single NLI test case."""
    
    def __init__(self, premise: str, hypothesis: str, expected_label: int, test_type: str, capability: str):
        self.premise = premise
        self.hypothesis = hypothesis
        self.expected_label = expected_label  # 0=entailment, 1=neutral, 2=contradiction
        self.test_type = test_type
        self.capability = capability
    
    def to_dict(self):
        return {
            'premise': self.premise,
            'hypothesis': self.hypothesis,
            'expected_label': self.expected_label,
            'test_type': self.test_type,
            'capability': self.capability
        }


class CheckListGenerator:
    """Generates test cases for CheckList behavioral testing."""
    
    # Label names for readability
    LABEL_NAMES = {0: 'entailment', 1: 'neutral', 2: 'contradiction'}
    LABEL_IDS = {'entailment': 0, 'neutral': 1, 'contradiction': 2}
    
    @staticmethod
    def negation_tests() -> List[NLITestCase]:
        """Test model's understanding of negation."""
        tests = []
        
        # Simple negation: negating hypothesis should flip entailment to contradiction
        tests.append(NLITestCase(
            premise="A dog is running",
            hypothesis="A dog is running",
            expected_label=0,  # entailment
            test_type="negation",
            capability="negation_handling"
        ))
        tests.append(NLITestCase(
            premise="A dog is running",
            hypothesis="A dog is not running",
            expected_label=2,  # contradiction
            test_type="negation",
            capability="negation_handling"
        ))
        
        # Double negation
        tests.append(NLITestCase(
            premise="The student is not absent",
            hypothesis="The student is present",
            expected_label=0,  # entailment (not absent ≈ present)
            test_type="negation",
            capability="negation_handling"
        ))
        
        # Negation in premise
        tests.append(NLITestCase(
            premise="John did not go to the store",
            hypothesis="John went to the store",
            expected_label=2,  # contradiction
            test_type="negation",
            capability="negation_handling"
        ))
        
        return tests
    
    @staticmethod
    def lexical_overlap_tests() -> List[NLITestCase]:
        """Test model's robustness to lexical overlap (surface patterns)."""
        tests = []
        
        # High lexical overlap, but different meaning (neutral)
        tests.append(NLITestCase(
            premise="The bank is on the river",
            hypothesis="The bank rejected the loan",
            expected_label=1,  # neutral (different senses of "bank")
            test_type="lexical_overlap",
            capability="lexical_sensitivity"
        ))
        
        # Synonym substitution should preserve entailment
        tests.append(NLITestCase(
            premise="The car is parked outside",
            hypothesis="The vehicle is parked outside",
            expected_label=0,  # entailment
            test_type="lexical_overlap",
            capability="lexical_sensitivity"
        ))
        
        # Lexical overlap without entailment
        tests.append(NLITestCase(
            premise="All dogs are animals",
            hypothesis="All animals are dogs",
            expected_label=2,  # contradiction
            test_type="lexical_overlap",
            capability="lexical_sensitivity"
        ))
        
        return tests
    
    @staticmethod
    def word_order_tests() -> List[NLITestCase]:
        """Test model's sensitivity to word order."""
        tests = []
        
        # Word order changes meaning
        tests.append(NLITestCase(
            premise="The dog chased the cat",
            hypothesis="The cat chased the dog",
            expected_label=2,  # contradiction
            test_type="word_order",
            capability="word_order_sensitivity"
        ))
        
        # Subject-verb-object order
        tests.append(NLITestCase(
            premise="John gave Mary a book",
            hypothesis="Mary gave John a book",
            expected_label=2,  # contradiction
            test_type="word_order",
            capability="word_order_sensitivity"
        ))
        
        # Modifier position
        tests.append(NLITestCase(
            premise="The big red car is fast",
            hypothesis="The red big car is fast",
            expected_label=0,  # entailment (modifier order doesn't change core meaning)
            test_type="word_order",
            capability="word_order_sensitivity"
        ))
        
        return tests
    
    @staticmethod
    def quantifier_tests() -> List[NLITestCase]:
        """Test model's understanding of quantifiers."""
        tests = []
        
        # Universal quantifier entailment
        tests.append(NLITestCase(
            premise="All cats are animals",
            hypothesis="Some animals are cats",
            expected_label=1,  # neutral (not necessarily entailed)
            test_type="quantifier",
            capability="quantifier_understanding"
        ))
        
        # Existential vs universal
        tests.append(NLITestCase(
            premise="Some students passed the exam",
            hypothesis="All students passed the exam",
            expected_label=2,  # contradiction (or neutral, but model should distinguish)
            test_type="quantifier",
            capability="quantifier_understanding"
        ))
        
        # Negated quantifier
        tests.append(NLITestCase(
            premise="Not all students attended",
            hypothesis="Some students did not attend",
            expected_label=0,  # entailment
            test_type="quantifier",
            capability="quantifier_understanding"
        ))
        
        return tests
    
    @staticmethod
    def temporal_tests() -> List[NLITestCase]:
        """Test model's understanding of temporal relationships."""
        tests = []
        
        # Past vs present
        tests.append(NLITestCase(
            premise="The man walked to the store yesterday",
            hypothesis="The man walks to the store",
            expected_label=1,  # neutral (different time)
            test_type="temporal",
            capability="temporal_reasoning"
        ))
        
        # Before/after relationships
        tests.append(NLITestCase(
            premise="John finished his homework before dinner",
            hypothesis="John finished his homework after dinner",
            expected_label=2,  # contradiction
            test_type="temporal",
            capability="temporal_reasoning"
        ))
        
        # Completed action
        tests.append(NLITestCase(
            premise="The project has been completed",
            hypothesis="The project is complete",
            expected_label=0,  # entailment
            test_type="temporal",
            capability="temporal_reasoning"
        ))
        
        return tests
    
    @staticmethod
    def world_knowledge_tests() -> List[NLITestCase]:
        """Test model's understanding of world knowledge."""
        tests = []
        
        # Geographic knowledge
        tests.append(NLITestCase(
            premise="Paris is in France",
            hypothesis="Paris is in Germany",
            expected_label=2,  # contradiction
            test_type="world_knowledge",
            capability="world_knowledge"
        ))
        
        # Semantic properties
        tests.append(NLITestCase(
            premise="A penguin is a bird",
            hypothesis="A penguin can fly",
            expected_label=2,  # contradiction
            test_type="world_knowledge",
            capability="world_knowledge"
        ))
        
        # Common sense
        tests.append(NLITestCase(
            premise="It was raining",
            hypothesis="The ground was wet",
            expected_label=1,  # neutral (likely but not certain)
            test_type="world_knowledge",
            capability="world_knowledge"
        ))
        
        return tests
    
    @staticmethod
    def compositional_tests() -> List[NLITestCase]:
        """Test model's compositional reasoning abilities."""
        tests = []
        
        # Conjunction handling
        tests.append(NLITestCase(
            premise="John is tall and smart",
            hypothesis="John is tall",
            expected_label=0,  # entailment
            test_type="compositional",
            capability="compositional_reasoning"
        ))
        
        # Disjunction
        tests.append(NLITestCase(
            premise="The book is either red or blue",
            hypothesis="The book is green",
            expected_label=2,  # contradiction
            test_type="compositional",
            capability="compositional_reasoning"
        ))
        
        # Embedded clauses
        tests.append(NLITestCase(
            premise="The student who won the award is from MIT",
            hypothesis="Someone from MIT won an award",
            expected_label=0,  # entailment
            test_type="compositional",
            capability="compositional_reasoning"
        ))
        
        return tests
    
    @classmethod
    def generate_all_tests(cls) -> List[NLITestCase]:
        """Generate all CheckList test cases."""
        all_tests = []
        all_tests.extend(cls.negation_tests())
        all_tests.extend(cls.lexical_overlap_tests())
        all_tests.extend(cls.word_order_tests())
        all_tests.extend(cls.quantifier_tests())
        all_tests.extend(cls.temporal_tests())
        all_tests.extend(cls.world_knowledge_tests())
        all_tests.extend(cls.compositional_tests())
        return all_tests


class NLIModelEvaluator:
    """Evaluates NLI models on CheckList test cases."""
    
    def __init__(self, model_name: str, device: str = 'cuda' if torch.cuda.is_available() else 'cpu'):
        self.device = device
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model.eval()
    
    def predict(self, premise: str, hypothesis: str) -> Tuple[int, np.ndarray]:
        """Predict NLI label for premise-hypothesis pair."""
        inputs = self.tokenizer(
            premise,
            hypothesis,
            truncation=True,
            max_length=512,
            padding=True,
            return_tensors='pt'
        ).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits[0].cpu().numpy()
            pred_label = np.argmax(logits)
        
        return int(pred_label), logits
    
    def evaluate_tests(self, tests: List[NLITestCase]) -> Dict:
        """Evaluate model on a set of test cases."""
        results = {
            'total_tests': len(tests),
            'correct': 0,
            'by_capability': {},
            'by_test_type': {},
            'test_results': []
        }
        
        for test in tests:
            pred_label, logits = self.predict(test.premise, test.hypothesis)
            is_correct = pred_label == test.expected_label
            
            results['correct'] += int(is_correct)
            
            # Track by capability
            if test.capability not in results['by_capability']:
                results['by_capability'][test.capability] = {'total': 0, 'correct': 0}
            results['by_capability'][test.capability]['total'] += 1
            results['by_capability'][test.capability]['correct'] += int(is_correct)
            
            # Track by test type
            if test.test_type not in results['by_test_type']:
                results['by_test_type'][test.test_type] = {'total': 0, 'correct': 0}
            results['by_test_type'][test.test_type]['total'] += 1
            results['by_test_type'][test.test_type]['correct'] += int(is_correct)
            
            # Store individual result
            results['test_results'].append({
                'test': test.to_dict(),
                'predicted_label': int(pred_label),
                'predicted_logits': logits.tolist(),
                'correct': bool(is_correct)
            })
        
        # Compute accuracies
        results['accuracy'] = results['correct'] / results['total_tests']
        
        for capability in results['by_capability']:
            stats = results['by_capability'][capability]
            stats['accuracy'] = stats['correct'] / stats['total']
        
        for test_type in results['by_test_type']:
            stats = results['by_test_type'][test_type]
            stats['accuracy'] = stats['correct'] / stats['total']
        
        return results


def print_results(results: Dict, model_name: str):
    """Print CheckList results in a human-readable format."""
    print('\n' + '='*80)
    print(f'CheckList Results for {model_name}')
    print('='*80)
    
    print(f'\nOverall Accuracy: {results["accuracy"]:.1%} ({results["correct"]}/{results["total_tests"]})')
    
    print('\n--- Accuracy by Capability ---')
    for capability, stats in sorted(results['by_capability'].items()):
        print(f'  {capability:30s}: {stats["accuracy"]:.1%} ({stats["correct"]}/{stats["total"]})')
    
    print('\n--- Accuracy by Test Type ---')
    for test_type, stats in sorted(results['by_test_type'].items()):
        print(f'  {test_type:30s}: {stats["accuracy"]:.1%} ({stats["correct"]}/{stats["total"]})')
    
    print('\n--- Failed Test Cases ---')
    failed = [r for r in results['test_results'] if not r['correct']]
    if failed:
        for i, result in enumerate(failed[:10], 1):  # Show first 10 failures
            test = result['test']
            pred = CheckListGenerator.LABEL_NAMES[result['predicted_label']]
            expected = CheckListGenerator.LABEL_NAMES[test['expected_label']]
            print(f'\n  Failure {i} ({test["capability"]}, {test["test_type"]}):')
            print(f'    Premise:   {test["premise"][:60]}...')
            print(f'    Hypothesis: {test["hypothesis"][:60]}...')
            print(f'    Expected:  {expected}, Got: {pred}')
    else:
        print('  All tests passed!')


def main():
    parser = argparse.ArgumentParser(description='CheckList behavioral testing for NLI models')
    parser.add_argument('--model', type=str, default='google/electra-small-discriminator',
                        help='HuggingFace model ID or local path to fine-tuned model')
    parser.add_argument('--model_name', type=str, default=None,
                        help='Display name for the model (optional)')
    parser.add_argument('--output_dir', type=str, default='checklist_results',
                        help='Directory to save results')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    
    model_name = args.model_name or args.model
    
    print(f'Loading model: {args.model}')
    evaluator = NLIModelEvaluator(args.model, device=args.device)
    
    print('Generating CheckList test cases...')
    tests = CheckListGenerator.generate_all_tests()
    print(f'Generated {len(tests)} test cases')
    
    print('\nEvaluating model on test cases...')
    results = evaluator.evaluate_tests(tests)
    
    # Print results to console
    print_results(results, model_name)
    
    # Save results to JSON
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    # Prepare results for JSON serialization (convert numpy types)
    results_serializable = {
        'model': args.model,
        'total_tests': results['total_tests'],
        'correct': results['correct'],
        'accuracy': float(results['accuracy']),
        'by_capability': {
            k: {kk: (float(vv) if isinstance(vv, (np.floating, float)) else vv) 
                for kk, vv in v.items()}
            for k, v in results['by_capability'].items()
        },
        'by_test_type': {
            k: {kk: (float(vv) if isinstance(vv, (np.floating, float)) else vv) 
                for kk, vv in v.items()}
            for k, v in results['by_test_type'].items()
        },
        'test_results': [
            {
                'test': r['test'],
                'predicted_label': int(r['predicted_label']),
                'predicted_logits': [float(x) for x in r['predicted_logits']],
                'correct': bool(r['correct'])
            }
            for r in results['test_results']
        ]
    }
    
    results_path = Path(args.output_dir) / 'checklist_results.json'
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results_serializable, f, indent=2)
    print(f'\nResults saved to {results_path}')
    
    # Save detailed test cases for reference
    tests_path = Path(args.output_dir) / 'test_cases.jsonl'
    with open(tests_path, 'w', encoding='utf-8') as f:
        for test in tests:
            f.write(json.dumps(test.to_dict()) + '\n')
    print(f'Test cases saved to {tests_path}')


if __name__ == '__main__':
    main()
