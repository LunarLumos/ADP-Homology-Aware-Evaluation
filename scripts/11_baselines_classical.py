"""Phase 6 - classical baselines across descriptor families, model families and
partition protocols.

Includes the baseline the audit made mandatory: a pure HOMOLOGY LOOKUP that
ignores every feature and predicts the label of the nearest training peptide by
sequence identity.  If that baseline is competitive, then the benchmark is
measuring retrieval, not learned biology.

TRAINING DATA ONLY.  The independent test files are never opened here.
"""
import os, sys, json, pickle, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import descriptors as ds

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (matthews_corrcoef, accuracy_score, roc_auc_score,
                             average_precision_score, f1_score, recall_score,
                             balanced_accuracy_score)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

SEED = 0
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
OUT = os.path.join(ROOT, "results")
os.makedirs(OUT, exist_ok=True)

PARTITIONS = ["random", "greedy0.9", "greedy0.7", "greedy0.5"]

MODELS = {
    "LR":  lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=8000, random_state=SEED)),
    "SVM": lambda: make_pipeline(StandardScaler(), SVC(probability=True, random_state=SEED)),
    "RF":  lambda: RandomForestClassifier(n_estimators=250, random_state=SEED, n_jobs=-1),
    "XGB": lambda: XGBClassifier(n_estimators=250, max_depth=5, learning_rate=0.08,
                                 subsample=0.9, colsample_bytree=0.8, n_jobs=-1,
                                 random_state=SEED, eval_metric="logloss", verbosity=0),
    "LGBM": lambda: LGBMClassifier(n_estimators=250, learning_rate=0.08, num_leaves=31,
                                   random_state=SEED, n_jobs=-1, verbose=-1),
}


def metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    return dict(
        MCC=matthews_corrcoef(y, yh), ACC=accuracy_score(y, yh),
        BACC=balanced_accuracy_score(y, yh),
        AUC=roc_auc_score(y, p) if len(set(y.tolist())) > 1 else np.nan,
        PRAUC=average_precision_score(y, p) if len(set(y.tolist())) > 1 else np.nan,
        F1=f1_score(y, yh, zero_division=0),
        Sn=recall_score(y, yh, pos_label=1, zero_division=0),
        Sp=recall_score(y, yh, pos_label=0, zero_division=0))


def agg(rows):
    keys = rows[0].keys()
    return {k: (float(np.nanmean([r[k] for r in rows])),
                float(np.nanstd([r[k] for r in rows]))) for k in keys}


def homology_lookup(M, y_tr, tr_idx, te_idx):
    """Score = identity to the nearest POSITIVE training peptide minus identity
    to the nearest NEGATIVE one, mapped to [0,1].  No features, no learning."""
    sub = M[np.ix_(te_idx, tr_idx)]
    ytr = y_tr[tr_idx]
    pos = sub[:, ytr == 1].max(axis=1) if (ytr == 1).any() else np.zeros(len(te_idx))
    neg = sub[:, ytr == 0].max(axis=1) if (ytr == 0).any() else np.zeros(len(te_idx))
    return (pos - neg + 1) / 2


CKPT = os.path.join(OUT, "baselines_classical_partial.csv")
import pandas as _pd
DONE, PRIOR = set(), []
if os.path.exists(CKPT):
    _d = _pd.read_csv(CKPT); PRIOR = _d.to_dict("records")
    DONE = {(r["layer"], r["partition"], r["features"], r["model"]) for r in PRIOR}
    print(f"resuming: {len(DONE)} cells cached", flush=True)


def ckpt(rows_):
    hdr = not os.path.exists(CKPT)
    _pd.DataFrame(rows_).to_csv(CKPT, mode="a", header=hdr, index=False)


results = list(PRIOR)
t0 = time.time()
for layer in ("layer1", "layer2"):
    B = BENCH[layer]
    seqs, y = B["train_seq"], B["y_train"]
    M = B["M_train"]
    blocks, _ = ds.build(seqs)
    L = blocks["LENGTH"]
    blocks["ALL"] = np.hstack([blocks[k] for k in ("AAC", "DPC", "KMER3", "CTD", "PseAAC", "PhysChem")])
    blocks["ALL_noLen"] = ds.residualise_length(
        np.hstack([blocks[k] for k in ("AAC", "DPC", "KMER3", "CTD", "PseAAC")]), L)
    print(f"\n{'='*118}\n{layer}: n={len(y)} pos={int(y.sum())}   "
          + "  ".join(f"{k}={v.shape[1]}D" for k, v in blocks.items()) + f"\n{'='*118}")

    for part in PARTITIONS:
        folds = B["folds"][part]
        # --- homology lookup, no features ---
        if (layer, part, "(none)", "HomologyLookup") not in DONE:
            rows = [metrics(y[te], homology_lookup(M, y, np.array(tr), np.array(te)))
                    for tr, te in folds]
            a = agg(rows)
            _r = dict(layer=layer, partition=part, features="(none)",
                      model="HomologyLookup", **{k: v[0] for k, v in a.items()},
                      **{k + "_sd": v[1] for k, v in a.items()})
            results.append(_r); ckpt([_r])
            print(f"  [{layer} {part:10s}] {'HomologyLookup':<22s} "
                  f"MCC {a['MCC'][0]:.3f}±{a['MCC'][1]:.3f}  ACC {a['ACC'][0]:.3f}"
                  f"  AUC {a['AUC'][0]:.3f}  PRAUC {a['PRAUC'][0]:.3f}", flush=True)

        for fname, X in blocks.items():
            for mname, mk in MODELS.items():
                if (layer, part, fname, mname) in DONE:
                    continue
                if fname in ("DPC", "KMER3", "CTD", "ALL", "ALL_noLen") and mname == "SVM":
                    continue  # SVM on wide blocks is slow and never competitive here
                rows = []
                for tr, te in folds:
                    clf = mk().fit(X[tr], y[tr])
                    p = clf.predict_proba(X[te])[:, 1]
                    rows.append(metrics(y[te], p))
                a = agg(rows)
                _r = dict(layer=layer, partition=part, features=fname, model=mname,
                          **{k: v[0] for k, v in a.items()},
                          **{k + "_sd": v[1] for k, v in a.items()})
                results.append(_r); ckpt([_r])
            best = max([r for r in results if r["layer"] == layer and r["partition"] == part
                        and r["features"] == fname], key=lambda r: r["MCC"])
            print(f"  [{layer} {part:10s}] {fname:<12s} best={best['model']:<5s} "
                  f"MCC {best['MCC']:.3f}±{best['MCC_sd']:.3f}  ACC {best['ACC']:.3f}"
                  f"  AUC {best['AUC']:.3f}  PRAUC {best['PRAUC']:.3f}", flush=True)
        print()

import pandas as pd
df = pd.DataFrame(results).drop_duplicates(subset=["layer","partition","features","model"], keep="last")
df.to_csv(os.path.join(OUT, "baselines_classical.csv"), index=False)
print(f"[saved] results/baselines_classical.csv   ({len(df)} rows, {time.time()-t0:.0f}s)")

print("\n" + "=" * 118)
print("HEADLINE: best classical model per layer x partition, vs the feature-free homology lookup")
print("=" * 118)
for layer in ("layer1", "layer2"):
    print(f"\n  {layer}")
    print(f"    {'partition':12s} {'best model':<26s} {'MCC':>14s} {'AUC':>7s} | "
          f"{'homology lookup MCC':>20s}")
    for part in PARTITIONS:
        sub = df[(df.layer == layer) & (df.partition == part) & (df.model != "HomologyLookup")]
        hl = df[(df.layer == layer) & (df.partition == part) & (df.model == "HomologyLookup")].iloc[0]
        b = sub.loc[sub.MCC.idxmax()]
        print(f"    {part:12s} {b.features + '/' + b.model:<26s} "
              f"{b.MCC:.3f}±{b.MCC_sd:.3f} {b.AUC:7.3f} | {hl.MCC:14.3f}±{hl.MCC_sd:.3f}")
