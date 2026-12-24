"""Phase 3/5 diagnostic - how much of the mother paper's signal is explained by
trivial, non-mechanistic descriptors (peptide length, bulk composition)?

TEST-SET LOCK: this script reads the TRAINING files only. Every number below is
a 10-fold cross-validation estimate on training data. The independent test files
are never opened here.
"""
import os, sys, json
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.metrics import (matthews_corrcoef, accuracy_score, roc_auc_score,
                             f1_score, recall_score)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_all, xy, ROOT, AA, f_length, f_aac, f_counts, f_dpc

SEED = 0
np.random.seed(SEED)
D = load_all()
OUT = os.path.join(ROOT, "results/audit")
os.makedirs(OUT, exist_ok=True)

LR = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, random_state=SEED))
RF = lambda: RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)


def cv_eval(X, y, name, mk_clf, n_repeats=5):
    cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=n_repeats, random_state=SEED)
    m = {k: [] for k in ("MCC", "ACC", "AUC", "F1", "Sn", "Sp")}
    for tr, te in cv.split(X, y):
        clf = clone(mk_clf()).fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        yh = (p >= 0.5).astype(int)
        m["MCC"].append(matthews_corrcoef(y[te], yh))
        m["ACC"].append(accuracy_score(y[te], yh))
        m["AUC"].append(roc_auc_score(y[te], p))
        m["F1"].append(f1_score(y[te], yh))
        m["Sn"].append(recall_score(y[te], yh, pos_label=1))
        m["Sp"].append(recall_score(y[te], yh, pos_label=0))
    row = {k: (float(np.mean(v)), float(np.std(v))) for k, v in m.items()}
    print(f"   {name:44s} " + "  ".join(f"{k} {row[k][0]:.3f}±{row[k][1]:.3f}"
                                        for k in ("MCC", "ACC", "AUC", "Sn", "Sp")))
    return row


results = {}
LAYERS = [("LAYER 1  ADP vs non-ADP", "L1tr", "ADP", "non-ADP",
           {"MCC": 0.886, "ACC": 0.943}, {"MCC": 0.841, "ACC": 0.940, "AUC": 0.986}),
          ("LAYER 2  T1D vs T2D", "L2tr", "T1D", "T2D",
           {"MCC": 0.917}, {"MCC": 0.858, "ACC": 0.966, "AUC": 0.993})]

for title, key, plab, nlab, paper_cv, paper_ind in LAYERS:
    seqs, y = xy(D[key])
    L = np.array([len(s) for s in seqs])
    print("=" * 118)
    print(f"{title}   n={len(y)}  {plab}={int(y.sum())}  {nlab}={int((1-y).sum())}"
          f"   [10-fold CV x5 repeats, TRAINING DATA ONLY]")
    print(f"   mother-paper ADP-Fuse, 10x10-fold CV : " +
          ", ".join(f"{k} {v:.3f}" for k, v in paper_cv.items()))
    print("=" * 118)

    # a threshold on raw length, with no learning whatsoever
    direction = -1 if L[y == 1].mean() < L[y == 0].mean() else 1
    print(f"   length alone, ranked (no model fitted)       AUC {roc_auc_score(y, direction*L):.3f}"
          f"     mean len {plab} {L[y==1].mean():.1f} vs {nlab} {L[y==0].mean():.1f}")

    blocks = [("LENGTH ONLY  (1 feature, LogReg)", f_length(seqs), LR),
              ("LENGTH ONLY  (1 feature, RF)", f_length(seqs), RF),
              ("AAC  (20D, length-normalised, LogReg)", f_aac(seqs), LR),
              ("AAC  (20D, length-normalised, RF)", f_aac(seqs), RF),
              ("AAC + LENGTH  (21D, RF)", np.hstack([f_aac(seqs), f_length(seqs)]), RF),
              ("RAW AA COUNTS  (20D, RF)  [length-leaky]", f_counts(seqs), RF),
              ("DPC  (400D, RF)", f_dpc(seqs), RF),
              ("DPC + AAC + LENGTH  (421D, RF)",
               np.hstack([f_dpc(seqs), f_aac(seqs), f_length(seqs)]), RF)]
    results[key] = {}
    for name, X, mk in blocks:
        results[key][name] = cv_eval(X, y, name, mk)
    print()

json.dump(results, open(os.path.join(OUT, "confound_baselines.json"), "w"), indent=2)
print(f"[saved] {OUT}/confound_baselines.json")
