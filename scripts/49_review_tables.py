"""Post-review (Reviewer 1, comments 2, 3 and 5) - one consolidated locked-evaluation table.

The locked-evaluation table of the main text mixes, in a single column,
  * two scoring events,
  * two decision thresholds (prior-corrected for one row, 0.5 for the rest), and
  * bootstrap intervals that 28_lock_and_test_v2.py computed at threshold 0.5 even
    for the row whose point estimate is reported at the prior-corrected threshold.

This script re-reads the two committed results files and writes every scored model
on one consistent footing: MCC at threshold 0.5 with the interval computed at that
same threshold, the prior-corrected MCC as a separate column, and an explicit note
of which scoring event the row belongs to and how the model was chosen.

It computes nothing new. Every number is copied from
    results/locked_test_results.csv       (first scoring event)
    results/locked_test_v2_results.csv    (second scoring event)
so no held-out file is opened and no model is fitted.

Output: results/review_locked_evaluation.csv, and a markdown rendering on stdout.
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT

RES = os.path.join(ROOT, "results")
e1 = pd.read_csv(os.path.join(RES, "locked_test_results.csv"))
e2 = pd.read_csv(os.path.join(RES, "locked_test_v2_results.csv"))
PUBLISHED = {"layer1": 0.841, "layer2": 0.858}

# (name in file, label for the manuscript, how the model was chosen)
FIRST = [
    ("Selected classical (ALL_noLen)",
     "Locked selection (length-residualised descriptors)",
     "selected by CV on >=0.7 cluster folds among untuned candidates; locked"),
    ("Classical (all desc., LGBM)",
     "Comparator: all descriptors, LightGBM, fixed hyperparameters",
     "pre-specified comparator; not the selected model"),
    ("Proposed (this work)", "Neural model (tuned)",
     "neural search on >=0.7 cluster folds (30 trials in artifacts/hpo_best.json)"),
    ("Length-only RF", "Length only", "control"),
    ("HomologyLookup", "Homology lookup", "control"),
]
SECOND = [
    ("ADP-Hybrid [homology-aware]", "Tuned hybrid, selected on >=0.7 cluster folds",
     "60-trial search, objective = MCC on >=0.7 cluster-grouped folds"),
    ("ADP-Hybrid [matched-protocol]", "Tuned hybrid, selected on random folds",
     "60-trial search, objective = MCC on random 10-fold CV (the published protocol)"),
]

rows = []
for layer in ("layer1", "layer2"):
    a = e1[(e1.layer == layer) & e1.stratum.isna() & e1.delta_MCC.isna()]
    for name, label, how in FIRST:
        d = a[(a.model == name) & a.threshold.str.startswith("0.500")].iloc[0]
        pc = a[(a.model == name) & a.threshold.str.contains("prior-corrected")].iloc[0]
        rows.append(dict(layer=layer, model=label, source_name=name, evaluation=1,
                         selection=how, MCC_at_050=d.MCC, CI_lo=d.MCC_lo, CI_hi=d.MCC_hi,
                         prior_corrected_threshold=float(pc.threshold.split()[0]),
                         MCC_at_prior_corrected=pc.MCC, ACC=d.ACC, Sn=d.Sn, Sp=d.Sp,
                         AUC=d.AUC, PRAUC=d.PRAUC))
    b = e2[(e2.layer == layer) & (e2.evaluation == "#2") & e2.stratum.isna()
           & e2.delta_MCC.isna()]
    for name, label, how in SECOND:
        d = b[(b.model == name) & (b.threshold == "0.500")].iloc[0]
        pc = b[(b.model == name) & ~b.threshold.isin(["0.500", "comparison"])].iloc[0]
        ci = b[b.model == name + " vs published"].iloc[0]
        rows.append(dict(layer=layer, model=label, source_name=name, evaluation=2,
                         selection=how, MCC_at_050=d.MCC, CI_lo=ci.MCC_lo, CI_hi=ci.MCC_hi,
                         prior_corrected_threshold=float(pc.threshold),
                         MCC_at_prior_corrected=pc.MCC, ACC=d.ACC, Sn=d.Sn, Sp=d.Sp,
                         AUC=d.AUC, PRAUC=d.PRAUC))

T = pd.DataFrame(rows)
T["published_MCC"] = T.layer.map(PUBLISHED)
T["CI_contains_published"] = (T.CI_lo <= T.published_MCC) & (T.published_MCC <= T.CI_hi)
T.to_csv(os.path.join(RES, "review_locked_evaluation.csv"), index=False)

for layer in ("layer1", "layer2"):
    print(f"\n### {layer}   (published MCC {PUBLISHED[layer]:.3f}; all intervals are for "
          f"threshold 0.5)\n")
    print("| Model | Eval. | MCC @0.5 [95% CI] | MCC @prior-corrected | Sn | Sp | AUC | "
          "CI contains published |")
    print("|---|---|---|---|---|---|---|---|")
    for _, r in T[T.layer == layer].iterrows():
        print(f"| {r.model} | {r.evaluation} | {r.MCC_at_050:.3f} "
              f"[{r.CI_lo:.3f}, {r.CI_hi:.3f}] | {r.MCC_at_prior_corrected:.3f} "
              f"(@{r.prior_corrected_threshold:.3f}) | {r.Sn:.3f} | {r.Sp:.3f} | "
              f"{r.AUC:.3f} | {'yes' if r.CI_contains_published else 'no'} |")
print(f"\n[saved] results/review_locked_evaluation.csv   ({len(T)} rows)")
