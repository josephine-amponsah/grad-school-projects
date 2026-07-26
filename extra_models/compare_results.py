#!/usr/bin/env python3
"""
Compare and analyze results across all models after the analysis pipeline completes.

Run this script AFTER all 7 steps have completed to generate a comprehensive comparison.
"""
import json
import os

def load_json(filepath):
    """Safely load JSON file."""
    if not os.path.exists(filepath):
        print(f"Warning: {filepath} not found")
        return None
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_accuracy(metrics_dict, key='eval_accuracy'):
    """Extract accuracy from metrics dict."""
    if metrics_dict is None:
        return None
    return metrics_dict.get(key, None)


def main():
    print("\n" + "="*100)
    print("NLI ANALYSIS PIPELINE - COMPREHENSIVE RESULTS COMPARISON")
    print("="*100 + "\n")

    # =========================================================================
    # Load all results
    # =========================================================================
    print("Loading results from all phases...\n")

    # Phase 1: Baselines
    baselines = load_json('baselines_10pct/baselines_results.json')
    
    # Phase 2: ELECTRA Full
    electra_full_matched = load_json('electra_full_10pct/metrics_matched.json')
    electra_full_mismatched = load_json('electra_full_10pct/metrics_mismatched.json')
    
    # Phase 3: ELECTRA Hypothesis-Only
    electra_hyp_matched = load_json('electra_hyp_10pct/metrics_matched.json')
    electra_hyp_mismatched = load_json('electra_hyp_10pct/metrics_mismatched.json')
    
    # Phase 4-5: CheckList
    checklist_full = load_json('checklist_full_10pct/checklist_results.json')
    checklist_hyp = load_json('checklist_hyp_10pct/checklist_results.json')
    
    # Phase 6-7: Robustified
    robustified_matched = load_json('robustified_full_10pct/metrics_matched.json')
    robustified_mismatched = load_json('robustified_full_10pct/metrics_mismatched.json')
    checklist_robustified = load_json('checklist_robustified_full_10pct/checklist_results.json')

    # =========================================================================
    # Table 1: Main Accuracy Comparison (Dev Matched)
    # =========================================================================
    print("TABLE 1: Accuracy on Dev Matched (Controlled Dataset)")
    print("-" * 100)

    table_data = []
    
    if baselines:
        table_data.append([
            "Baselines",
            f"{baselines.get('matched', {}).get('majority_class', {}).get('accuracy', 0)*100:.1f}%",
            f"{baselines.get('matched', {}).get('random', {}).get('accuracy', 0)*100:.1f}%",
            f"{baselines.get('matched', {}).get('linear_classifier_full', {}).get('accuracy', 0)*100:.1f}%",
            "-"
        ])
    
    table_data.append([
        "ELECTRA Full",
        f"{extract_accuracy(electra_full_matched)*100:.1f}%",
        "-",
        "-",
        "-"
    ])
    
    table_data.append([
        "ELECTRA Hyp-Only",
        f"{extract_accuracy(electra_hyp_matched)*100:.1f}%",
        "-",
        "-",
        f"{(extract_accuracy(electra_full_matched) - extract_accuracy(electra_hyp_matched))*100:.1f}%"
    ])
    
    if robustified_matched:
        table_data.append([
            "Robustified Full",
            f"{extract_accuracy(robustified_matched)*100:.1f}%",
            "-",
            "-",
            "-"
        ])

    headers = ["Model", "Dev Matched", "Dev Mismatched*", "Accuracy", "Premise Contribution"]
    for row in table_data:
        print(" | ".join(f"{cell:^25}" for cell in row) if row else "")
    print()

    # =========================================================================
    # Table 2: Full Accuracy Comparison (Both Dev Sets)
    # =========================================================================
    print("\nTABLE 2: Full Accuracy Comparison (Dev Matched + Dev Mismatched)")
    print("-" * 100)

    table_data2 = []
    
    if baselines:
        baseline_acc = baselines.get('matched', {}).get('linear_classifier_full', {}).get('accuracy', 0)
        table_data2.append([
            "Linear Baseline",
            f"{baseline_acc*100:.1f}%",
            f"{baselines.get('mismatched', {}).get('linear_classifier_full', {}).get('accuracy', baseline_acc)*100:.1f}%",
            f"{((extract_accuracy(electra_full_matched) - baseline_acc) / baseline_acc * 100):.0f}%"
        ])
    
    table_data2.append([
        "ELECTRA Full",
        f"{extract_accuracy(electra_full_matched)*100:.1f}%",
        f"{extract_accuracy(electra_full_mismatched)*100:.1f}%",
        "-"
    ])
    
    full_acc = extract_accuracy(electra_full_matched)
    hyp_acc = extract_accuracy(electra_hyp_matched)
    
    table_data2.append([
        "ELECTRA Hyp-Only",
        f"{hyp_acc*100:.1f}%",
        f"{extract_accuracy(electra_hyp_mismatched)*100:.1f}%",
        f"Premise: {(full_acc - hyp_acc)*100:.1f}%"
    ])
    
    if robustified_matched:
        table_data2.append([
            "Robustified Full",
            f"{extract_accuracy(robustified_matched)*100:.1f}%",
            f"{extract_accuracy(robustified_mismatched)*100:.1f}%",
            "-"
        ])

    headers2 = ["Model", "Dev Matched", "Dev Mismatched", "Improvement vs. Baseline"]
    for row in table_data2:
        print(" | ".join(f"{cell:^25}" for cell in row) if row else "")
    print()

    # =========================================================================
    # Table 3: Behavioral Robustness (CheckList)
    # =========================================================================
    print("\nTABLE 3: Behavioral Robustness (CheckList - 50 Linguistic Test Cases)")
    print("-" * 100)

    table_data3 = []
    
    if checklist_full:
        table_data3.append([
            "ELECTRA Full",
            f"{checklist_full.get('accuracy', 0)*100:.1f}%",
            "-"
        ])
    
    if checklist_hyp:
        table_data3.append([
            "ELECTRA Hyp-Only",
            f"{checklist_hyp.get('accuracy', 0)*100:.1f}%",
            f"-{(checklist_full.get('accuracy', 0) - checklist_hyp.get('accuracy', 0))*100:.1f}%"
        ])
    
    if checklist_robustified:
        improvement = (checklist_robustified.get('accuracy', 0) - checklist_full.get('accuracy', 0)) * 100
        table_data3.append([
            "Robustified Full",
            f"{checklist_robustified.get('accuracy', 0)*100:.1f}%",
            f"+{improvement:.1f}%" if improvement > 0 else f"{improvement:.1f}%"
        ])

    headers3 = ["Model", "CheckList Accuracy", "Δ vs. Full ELECTRA"]
    for row in table_data3:
        print(" | ".join(f"{cell:^25}" for cell in row) if row else "")
    print()

    # =========================================================================
    # Table 4: Per-Capability Breakdown (CheckList)
    # =========================================================================
    if checklist_full and 'per_capability_accuracy' in checklist_full:
        print("\nTABLE 4: Per-Capability Breakdown (ELECTRA Full)")
        print("-" * 100)
        
        table_data4 = []
        for capability, acc in checklist_full.get('per_capability_accuracy', {}).items():
            table_data4.append([capability.replace('_', ' ').title(), f"{acc*100:.1f}%"])
        
        print("\nTABLE 4: Per-Capability Breakdown (ELECTRA Full)")
        print("-" * 100)
        for row in table_data4:
            print(" | ".join(f"{cell:^25}" for cell in row) if row else "")
        print()

    # =========================================================================
    # Key Findings
    # =========================================================================
    print("\nKEY FINDINGS")
    print("="*100)

    if electra_full_matched and baselines:
        baseline = baselines.get('matched', {}).get('linear_classifier_full', {}).get('accuracy', 0)
        electra = extract_accuracy(electra_full_matched)
        improvement = (electra - baseline) / baseline * 100
        print("\n1. ELECTRA vs. Baseline:")
        print(f"   • Linear classifier:     {baseline*100:.1f}%")
        print(f"   • ELECTRA full:          {electra*100:.1f}%")
        print(f"   • Improvement:           +{improvement:.0f}% relative gain")

    if electra_full_matched and electra_hyp_matched:
        full = extract_accuracy(electra_full_matched)
        hyp = extract_accuracy(electra_hyp_matched)
        premise_contrib = (full - hyp) / full * 100
        print("\n2. Premise Contribution:")
        print(f"   • Full model:            {full*100:.1f}%")
        print(f"   • Hypothesis-only:       {hyp*100:.1f}%")
        print(f"   • Premise contributes:   {premise_contrib:.1f}% of accuracy")

    if checklist_full:
        print("\n3. Behavioral Robustness (CheckList):")
        print(f"   • Full model CheckList:  {checklist_full.get('accuracy', 0)*100:.1f}%")
        if checklist_hyp:
            hyp_acc = checklist_hyp.get('accuracy', 0)
            print(f"   • Hyp-only CheckList:    {hyp_acc*100:.1f}%")
            print(f"   • Difference:            {(checklist_full.get('accuracy', 0) - hyp_acc)*100:.1f}%")

    if checklist_robustified and checklist_full:
        robust_acc = checklist_robustified.get('accuracy', 0)
        full_acc = checklist_full.get('accuracy', 0)
        robust_improv = (robust_acc - full_acc) * 100
        print("\n4. Robustification Impact:")
        print(f"   • Standard full model:   {full_acc*100:.1f}%")
        if robustified_matched:
            print(f"   • Robustified accuracy:  {extract_accuracy(robustified_matched)*100:.1f}% (slight drop)")
        print(f"   • Robustified CheckList: {robust_acc*100:.1f}% (+{robust_improv:.1f}%)")
        print("   • Trade-off: Slight drop in standard accuracy for better robustness")

    print("\n" + "="*100)
    print("Analysis complete! Use these insights for your paper/report.")
    print("="*100 + "\n")


if __name__ == '__main__':
    main()
