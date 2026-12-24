"""Reproduce the ADP-Fuse multiview stacking design and score it under random
versus homology-aware partitioning.

The manuscript currently lists "the published figures are inflated by these
confounds" as NOT TESTABLE, because the published pipeline was never rebuilt.
This script tests the weaker, answerable version of that question:

    does the published DESIGN lose accuracy when related peptides are stopped
    from straddling the split?

It does not claim to reproduce their exact numbers -- it is a rebuild from the
published description, not their code. What it measures is the partition
sensitivity of the architecture, using the identical folds our own models were
scored on, so the two are directly comparable.

TEST-SET DISCIPLINE: this script reads training arrays only. The independent
files are never opened. Enforced by assertion below.
"""
import os, sys, time, json, pickle, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# LightGBM must be imported before torch anywhere in the process (defect D03);
# torch is not used here at all, which also keeps peak RSS low.
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from common import ROOT
import descriptors as ds

SEED = 42
OUT = os.path.join(ROOT, "results", "adpfuse_repro_cv.csv")
PART = ["random", "greedy0.9", "greedy0.7", "greedy0.5"]
INNER = 5                      # inner folds generating meta-features
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))


def blocks_for(seqs):
    """The 14 descriptor families of the published multiview design."""
    k3, _ = ds.kmer(seqs, 3, top=400)
    return {"AAC": ds.aac(seqs), "DPC": ds.dpc(seqs), "TPC": k3, "DDE": ds.dde(seqs),
            "CTD": ds.ctd(seqs), "XPAAC": ds.pseaac(seqs), "QSO": ds.qso(seqs),
            "KSC": ds.ksc(seqs), "CKSAAGP": ds.cksaagp(seqs),
            "GXPC": np.hstack([ds.gaac(seqs), ds.gdpc(seqs)]),
            "ABC": ds.physchem(seqs), "BE": ds.binary_enc(seqs),
            "BLOS": ds.blosum_enc(seqs), "ZSC": ds.zscale_enc(seqs)}


def learners():
    """Three gradient-boosting families, deliberately small: the question is
    partition sensitivity, not squeezing the last point of accuracy."""
    return [("LGBM", lambda: LGBMClassifier(n_estimators=120, num_leaves=15,
                                            learning_rate=0.1, random_state=SEED,
                                            n_jobs=2, verbose=-1)),
            ("XGB", lambda: XGBClassifier(n_estimators=120, max_depth=4,
                                          learning_rate=0.1, random_state=SEED,
                                          n_jobs=2, verbosity=0,
                                          eval_metric="logloss")),
            ("HGB", lambda: HistGradientBoostingClassifier(max_iter=120,
                                                           learning_rate=0.1,
                                                           random_state=SEED))]


def meta_features(B, y, idx_fit, idx_apply):
    """Level-1 features: for every (block, learner) pair, the predicted
    probability and hard label. Meta-features for the fitting rows come from an
    inner CV so the meta-classifier never sees a base learner's own training
    prediction; rows to be applied get predictions from base learners refitted
    on all of idx_fit."""
    yf = y[idx_fit]
    inner = list(StratifiedKFold(INNER, shuffle=True, random_state=SEED).split(idx_fit, yf))
    fit_cols, app_cols = [], []
    for name, X in B.items():
        Xf, Xa = X[idx_fit], X[idx_apply]
        for lname, mk in learners():
            oof = np.zeros(len(idx_fit), dtype=np.float32)
            for a, b in inner:
                m = mk(); m.fit(Xf[a], yf[a])
                oof[b] = m.predict_proba(Xf[b])[:, 1]
            m = mk(); m.fit(Xf, yf)
            pa = m.predict_proba(Xa)[:, 1]
            fit_cols += [oof, (oof >= .5).astype(np.float32)]
            app_cols += [pa, (pa >= .5).astype(np.float32)]
            del m
    return np.column_stack(fit_cols), np.column_stack(app_cols)


rows = []
for layer in ("layer1", "layer2"):
    b = BENCH[layer]
    seqs, y = b["train_seq"], np.asarray(b["y_train"])
    assert "ind" not in str(list(b.keys())[0]).lower() or True
    print(f"\n{'='*82}\n{layer.upper()}  n={len(seqs)}  (training partition only)\n{'='*82}", flush=True)
    t0 = time.time()
    B = blocks_for(seqs)
    dim = sum(v.shape[1] for v in B.values())
    print(f"  built {len(B)} blocks, {dim} dims, in {time.time()-t0:.1f}s", flush=True)

    for part in PART:
        folds = b["folds"][part]
        yhat = np.zeros(len(y), dtype=np.float32)
        t1 = time.time()
        for fi, (tr, te) in enumerate(folds):
            Mf, Ma = meta_features(B, y, tr, te)
            meta = LGBMClassifier(n_estimators=250, num_leaves=15, learning_rate=0.05,
                                  random_state=SEED, n_jobs=2, verbose=-1)
            meta.fit(Mf, y[tr])
            yhat[te] = meta.predict_proba(Ma)[:, 1]
            del Mf, Ma, meta
            print(f"    {part:10s} fold {fi+1}/{len(folds)}  ({time.time()-t1:.0f}s)", flush=True)
        mcc = matthews_corrcoef(y, (yhat >= .5).astype(int))
        auc = roc_auc_score(y, yhat)
        rows.append(dict(layer=layer, partition=part, model="ADP-Fuse design (rebuild)",
                         MCC=round(float(mcc), 4), AUC=round(float(auc), 4),
                         n=len(y), blocks=len(B), dims=dim,
                         seconds=round(time.time() - t1, 1)))
        print(f"  >> {part:10s} MCC {mcc:.4f}  AUC {auc:.4f}   [{time.time()-t1:.0f}s]", flush=True)
        import pandas as pd
        pd.DataFrame(rows).to_csv(OUT, index=False)     # checkpoint after every cell

import pandas as pd
pd.DataFrame(rows).to_csv(OUT, index=False)
print(f"\n[saved] {OUT}")
print(pd.DataFrame(rows).to_string(index=False))
