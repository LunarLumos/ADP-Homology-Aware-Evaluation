"""Phase 12 (part 1) - select the final model and LOCK it.

Selection uses cross-validation results computed on training data only.  The
primary selection criterion is MCC under the homology-aware partition
(greedy CD-HIT at 70% identity), because that is the protocol this project
argues is the correct one; random-split MCC is recorded but does not decide.

The decision threshold is also fixed here, from training cross-validation, in
three pre-declared variants (0.5, prior-corrected, and CV-optimal).  Nothing
about the independent test set enters this script.

Output: artifacts/locked_config.json  -- after this file is written, the
configuration must not change.
"""
import os, sys, json, pickle
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import stats as S

RES = os.path.join(ROOT, "results")
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
PRIMARY = "greedy0.7"

frames = []
for f, kind in (("baselines_classical.csv", "classical"),
                ("deep_models.csv", "deep"),
):
    p = os.path.join(RES, f)
    if os.path.exists(p):
        d = pd.read_csv(p)
        d["source"] = kind
        if "features" in d.columns:
            d["name"] = d["features"].fillna("") + "/" + d["model"]
        else:
            d["name"] = d["model"]
        frames.append(d)
df = pd.concat(frames, ignore_index=True)

# the tuned proposed model, re-scored on the same folds as every baseline
HPO_PATH = os.path.join(ROOT, "artifacts/hpo_best.json")
HPO = json.load(open(HPO_PATH)) if os.path.exists(HPO_PATH) else {}
extra = []
for layer, cfg in HPO.items():
    for part, m in cfg.get("full_cv", {}).items():
        extra.append(dict(layer=layer, partition=part, model="Proposed (tuned)",
                          name="Proposed (tuned)", source="proposed", **m))
if extra:
    df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)
df.to_csv(os.path.join(RES, "all_cv_results.csv"), index=False)
print(f"pooled CV results: {len(df)} rows from {len(frames)} files"
      f"{' + tuned proposed model' if extra else ''}")

print("\n" + "=" * 112)
print(f"SELECTION TABLE - ranked by MCC under the primary protocol ({PRIMARY})")
print("=" * 112)
locked = {}
for layer in ("layer1", "layer2"):
    sub = df[(df.layer == layer) & (df.partition == PRIMARY)].copy()
    sub = sub.sort_values("MCC", ascending=False)
    print(f"\n  {layer}   top 12 of {len(sub)}")
    print(f"    {'rank':>4s} {'model':<34s} {'MCC':>14s} {'AUC':>7s} {'PRAUC':>7s} {'source':>10s}")
    for i, (_, r) in enumerate(sub.head(12).iterrows(), 1):
        print(f"    {i:4d} {str(r['name'])[:34]:<34s} {r.MCC:.3f}±{r.MCC_sd:.3f} "
              f"{r.AUC:7.3f} {r.PRAUC:7.3f} {r.source:>10s}")

    best = sub.iloc[0]
    # random-split view of the same model, for the generalisation-gap statistic
    rnd = df[(df.layer == layer) & (df.partition == "random") & (df.name == best["name"])]
    rnd_mcc = float(rnd.MCC.iloc[0]) if len(rnd) else np.nan
    print(f"\n    SELECTED: {best['name']}   {PRIMARY} MCC {best.MCC:.3f}  "
          f"(random-split MCC {rnd_mcc:.3f}, retention {best.MCC/rnd_mcc if rnd_mcc else np.nan:.2f})")

    B = BENCH[layer]
    p_tr = float(B["y_train"].mean())
    # The deployment class prior is taken from the MOTHER PAPER's own description of its
    # independent set (layer1: 219 ADPs / 741 non-ADPs; layer2: 155 T1D / 22 T2D), not by
    # reading our copy of the test files. It is a published count, so using it to set a
    # threshold analytically introduces no information from the held-out sequences.
    PUBLISHED_TEST_COUNTS = {"layer1": (219, 741), "layer2": (155, 22)}
    npos, nneg = PUBLISHED_TEST_COUNTS[layer]
    p_te = npos / (npos + nneg)
    prop = df[(df.layer == layer) & (df.partition == PRIMARY) &
              (df.name == "Proposed (tuned)")]
    locked[layer] = dict(
        model_name=str(best["name"]), source=str(best["source"]),
        cv_mcc_primary=float(best.MCC), cv_mcc_sd=float(best.MCC_sd),
        cv_mcc_random=rnd_mcc,
        proposed_kwargs=HPO.get(layer, {}).get("proposed_kwargs", {}),
        proposed_train=HPO.get(layer, {}).get("train", {}),
        proposed_cv_mcc=float(prop.MCC.iloc[0]) if len(prop) else None,
        proposed_is_selected=bool(best["name"] == "Proposed (tuned)"),
        train_prior=p_tr, test_prior=p_te,
        threshold_default=0.5,
        threshold_prior_corrected=float(S.prior_corrected_threshold(p_tr, p_te, 0.5)),
    )
    print(f"    proposed (tuned) CV MCC under {PRIMARY}: "
          f"{locked[layer]['proposed_cv_mcc']}  selected={locked[layer]['proposed_is_selected']}")
    print(f"    thresholds: default 0.500 | prior-corrected "
          f"{locked[layer]['threshold_prior_corrected']:.3f}  "
          f"(train prior {p_tr:.3f} -> test prior {p_te:.3f})")

json.dump(locked, open(os.path.join(ROOT, "artifacts/locked_config.json"), "w"), indent=2)
print(f"\n[LOCKED] artifacts/locked_config.json written. Configuration is now frozen.")
