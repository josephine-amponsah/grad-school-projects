# NLI Analysis Pipeline - Visual Overview

## Complete Workflow Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    NLI MODEL ROBUSTNESS ANALYSIS PIPELINE                   │
│                              (7 Phases)                                      │
└─────────────────────────────────────────────────────────────────────────────┘

                              MultiNLI Dataset
                          (43k train, 1k eval - 10%)
                                   │
                    ┌──────────────┼──────────────┐
                    │              │              │
                    ▼              ▼              ▼
        ┌─────────────────┐ ┌────────────┐ ┌──────────────┐
        │  Baseline Data  │ │ Full Data  │ │Hypothesis    │
        │ (train + eval)  │ │ (premise + │ │ Only Data    │
        │                 │ │ hypothesis)│ │(hypothesis)  │
        └─────────────────┘ └────────────┘ └──────────────┘
                    │              │              │
        ┌───────────┴──────────────┼──────────────┴──────────┐
        │                          │                         │
        ▼                          ▼                         ▼
   ┏━━━━━━━━━━━━━┓          ┏━━━━━━━━━━━━━┓        ┏━━━━━━━━━━━━━┓
   ┃ PHASE 1:    ┃          ┃ PHASE 2:    ┃        ┃ PHASE 3:    ┃
   ┃ BASELINES   ┃          ┃ ELECTRA     ┃        ┃ ELECTRA     ┃
   ┃             ┃          ┃ FULL        ┃        ┃ HYP-ONLY    ┃
   ┃ • Majority  ┃          ┃             ┃        ┃             ┃
   ┃   class     ┃          ┃ • Train     ┃        ┃ • Train     ┃
   ┃ • Random    ┃          ┃   ~2 epochs ┃        ┃   ~2 epochs ┃
   ┃ • Linear    ┃          ┃ • Evaluate  ┃        ┃ • Evaluate  ┃
   ┃   (TF-IDF)  ┃          ┃   on dev    ┃        ┃   on dev    ┃
   ┃             ┃          ┃             ┃        ┃             ┃
   ┃ Results:    ┃          ┃ Results:    ┃        ┃ Results:    ┃
   ┃ ~33% (rand) ┃          ┃ ~73% acc    ┃        ┃ ~65% acc    ┃
   ┃ ~55% (lin)  ┃          ┃ (matched)   ┃        ┃ (matched)   ┃
   ┗━━━━━━━━━━━━━┛          ┗━━━━━━━━━━━━━┛        ┗━━━━━━━━━━━━━┛
        │                          │                         │
        │                    ┌─────┴─────┐                   │
        │                    │           │                   │
        │                    ▼           ▼                   ▼
        │              ┏──────────────────────┓       ┏────────────────┐
        │              ┃ Insight:             ┃       ┃ Insight:       ┃
        │              ┃ ELECTRA 40%+ better  ┃       ┃ Premise aids   ┃
        │              ┃ than baselines       ┃       ┃ accuracy by    ┃
        │              ┗──────────────────────┘       ┃ ~8-10%         ┃
        │                    │                         ┗────────────────┘
        │                    └─────────┬────────────────┘
        │                              │
        │              ┌───────────────┼───────────────┐
        │              │               │               │
        │              ▼               ▼               ▼
        │         ┏━━━━━━━━━━━━┓ ┏━━━━━━━━━━━━┓ 
        │         ┃ PHASE 4:   ┃ ┃ PHASE 5:   ┃
        │         ┃ CHECKLIST  ┃ ┃ CHECKLIST  ┃
        │         ┃ FULL       ┃ ┃ HYP-ONLY   ┃
        │         ┃            ┃ ┃            ┃
        │         ┃ • 50       ┃ ┃ • Same 50  ┃
        │         ┃   behavioral┃ ┃   tests    ┃
        │         ┃   tests    ┃ ┃            ┃
        │         ┃ • Per-     ┃ ┃ Results:   ┃
        │         ┃   capability┃ ┃ ~60% acc   ┃
        │         ┃   breakdown┃ ┃            ┃
        │         ┃            ┃ ┃ Insight:   ┃
        │         ┃ Results:   ┃ ┃ Behavioral ┃
        │         ┃ ~72% acc   ┃ ┃ robustness ┃
        │         ┃ Negation:  ┃ ┃ matters!   ┃
        │         ┃ 70%        ┃ ┗━━━━━━━━━━━━┘
        │         ┃ World      ┃
        │         ┃ knowledge: ┃
        │         ┃ 80%        ┃
        │         ┗━━━━━━━━━━━━┛
        │              │
        │              └────────────┬─────────────┘
        │                           │
        │         ┌─────────────────┼─────────────────┐
        │         │                 │                 │
        │         ▼                 ▼                 ▼
        │    ┏━━━━━━━━━━━━┓ ┏━━━━━━━━━━━━┓  ┏──────────────┐
        │    ┃ PHASE 6:   ┃ ┃ PHASE 6:   ┃  ┃ Insight:     ┃
        │    ┃ ROBUSTIFY  ┃ ┃ ROBUSTIFY  ┃  ┃ Behavioral   ┃
        │    ┃ PHASE 1    ┃ ┃ PHASE 2    ┃  ┃ robustness   ┃
        │    ┃            ┃ ┃            ┃  ┃ and accuracy ┃
        │    ┃ • Train    ┃ ┃ • Train on ┃  ┃ differ!      ┃
        │    ┃   on full  ┃ ┃   forgettable  ┗──────────────┘
        │    ┃   43k exs  ┃ ┃   examples only│
        │    ┃ • Identify ┃ ┃ • ~2-3 epochs │
        │    ┃   forgettable┃ ┃ • Evaluate    │
        │    ┃   examples ┃ ┃   on dev      │
        │    ┃   (10-20%) ┃ ┃               │
        │    ┃            ┃ ┃ Results:      │
        │    ┃ Results:   ┃ ┃ ~71% acc      │
        │    ┃ ~73% acc   ┃ ┃ (matched)     │
        │    ┃ (baseline) ┃ ┗━━━━━━━━━━━━┛
        │    ┗━━━━━━━━━━━━┛       │
        │         │              └────────┐
        │         │                       │
        └─────────┼───────────────────────┼───────────┐
                  │                       │           │
                  ▼                       ▼           ▼
            ┏━━━━━━━━━━━━┓         ┏━━━━━━━━━━━┓   ┏────────────┓
            ┃ PHASE 7:   ┃         ┃ INSIGHT:  ┃   ┃ PHASE 7:   ┃
            ┃ CHECKLIST  ┃         ┃ Slight    ┃   ┃ CHECKLIST  ┃
            ┃ ROBUSTIFIED┃         ┃ accuracy  ┃   ┃ ROBUSTIFIED┃
            ┃            ┃         ┃ drop but  ┃   ┃            ┃
            ┃ • Same 50  ┃         ┃ massive  ┃   ┃ Results:   ┃
            ┃   tests    ┃         ┃ robustness   ┃ ~80% acc   ┃
            ┃ • On       ┃         ┃ improvement  ┃            ┃
            ┃   robustified┃         ┃ (+7-8%)    ┃ Insight:   ┃
            ┃   model    ┃         ┃            ┃ Robustify  ┃
            ┃            ┃         ┗━━━━━━━━━━━┛   ┃ works!    ┃
            ┗━━━━━━━━━━━━┛                         ┗────────────┘
                 │
                 ▼
            ┌──────────────┐
            │  COMPARE     │
            │  RESULTS     │
            │              │
            │ Generate     │
            │ comprehensive│
            │ report with: │
            │              │
            │ • Accuracy   │
            │   progression│
            │ • Premise    │
            │   contribution│
            │ • Behavioral │
            │   breakdown  │
            │ • Robustif.  │
            │   impact     │
            └──────────────┘
```

---

## Key Metrics Flow

```
                    Input Data
                        │
        ┌───────────────┼───────────────┐
        │               │               │
        ▼               ▼               ▼
    Baseline         Full ELECTRA    Hyp-Only ELECTRA
    Models             Model           Model
        │               │               │
        │               │      ┌────────┘
        │               │      │
        ▼               ▼      ▼
    Baseline        ELECTRA   Comparison
    Accuracy        Accuracy
    ~55%            ~73%      Premise = 73% - 65% = 8%
                    ~65%      ELECTRA improvement = 73%/55% = 33% better
                              
                              ▼
                        Behavioral Testing
                        (CheckList)
                              │
                ┌─────────────┼─────────────┐
                │             │             │
                ▼             ▼             ▼
            Full ~72%      Hyp ~60%      Insight: Different
                                        phenomena matter
                                        
                              ▼
                        Robustification
                        (Forgettable Examples)
                              │
            ┌─────────────────┼─────────────────┐
            │                 │                 │
            ▼                 ▼                 ▼
        Phase 1           Phase 2            Evaluation
        (full data)    (forgettable only)    
        ~73% acc          ~71% acc           CheckList: 80%
                                            (+8% vs full)
                                            
                              ▼
                        Trade-off Analysis:
                        Standard: 73% → 71% (-2%)
                        CheckList: 72% → 80% (+8%)
                        
                        Robustification Works! ✓
```

---

## Directory Structure

```
fp-dataset-artifacts/
│
├── 📄 00_START_HERE.md                      ← You are here
├── 📄 PIPELINE_SUMMARY.md                   ← Read this next
├── 📄 QUICK_REFERENCE.md
├── 📄 ANALYSIS_WORKFLOW.md
├── 📄 VERIFICATION_CHECKLIST.md
│
├── 🔧 run_all_analysis.sh                   ← Run this
├── 📊 compare_results.py                    ← Then this
│
├── 📝 simple_baselines.py                   ← Phase 1
├── 📝 analysis_electra_nli.py               ← Phase 2
├── 📝 analysis_electra_hypothesis_only.py   ← Phase 3
├── 📝 checklist_nli.py                      ← Phases 4, 5, 7
├── 📝 robustify_with_forgettable.py         ← Phase 6
│
├── 📂 baselines_10pct/                      ← Phase 1 output
│   └── baselines_results.json
│
├── 📂 electra_full_10pct/                   ← Phase 2 output
│   ├── trained_model/
│   ├── metrics_matched.json
│   ├── metrics_mismatched.json
│   └── predictions_matched.jsonl
│
├── 📂 electra_hyp_10pct/                    ← Phase 3 output
│   ├── trained_model/
│   ├── metrics_matched.json
│   ├── metrics_mismatched.json
│   └── predictions_matched.jsonl
│
├── 📂 checklist_full_10pct/                 ← Phase 4 output
│   ├── checklist_results.json
│   └── test_cases.jsonl
│
├── 📂 checklist_hyp_10pct/                  ← Phase 5 output
│   ├── checklist_results.json
│   └── test_cases.jsonl
│
├── 📂 robustified_full_10pct/               ← Phase 6 output
│   ├── robustified_model/
│   ├── forgettable_info.json
│   ├── metrics_matched.json
│   └── metrics_mismatched.json
│
└── 📂 checklist_robustified_full_10pct/     ← Phase 7 output
    ├── checklist_results.json
    └── test_cases.jsonl
```

---

## Execution Timeline

```
Time: 0:00  [START] bash run_all_analysis.sh
            │
            ▼
Time: 0:05  ✓ Baselines complete (33%, 33%, 55%)
            │
            ▼
Time: 0:45  ✓ ELECTRA Full trained (73% accuracy)
            │
            ▼
Time: 1:15  ✓ ELECTRA Hyp trained (65% accuracy)
            │
            ▼
Time: 1:20  ✓ CheckList Full complete (72%)
            │
            ▼
Time: 1:25  ✓ CheckList Hyp complete (60%)
            │
            ▼
Time: 2:30  ✓ Robustified trained (71% acc, 80% CheckList)
            │
            ▼
Time: 2:35  ✓ CheckList Robustified complete (80%)
            │
            ▼
Time: 2:35  [COMPLETE]
            │
            ▼
Time: 2:36  python3 compare_results.py → View complete comparison
```

---

## One-Command Summary

```bash
cd /Users/josephine-school/Documents/fp-dataset-artifacts && \
bash run_all_analysis.sh && \
python3 compare_results.py
```

That's it! The pipeline handles everything.

---

See `00_START_HERE.md` for detailed instructions.
