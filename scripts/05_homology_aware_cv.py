"""Phase 13 pilot - random CV vs homology-aware (cluster) CV.

The single most important question for this project: does the reported performance
survive when homologous peptides are prevented from straddling the split?

TEST-SET LOCK: training files only. Clusters are derived from the training set
alone; the independent test files are not opened.
"""
import os, sys, json
import numpy as np
from Bio import Align
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.metrics import matthews_corrcoef, accuracy_score, roc_auc_score, recall_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_all, xy, ROOT, f_aac, f_dpc, f_length

SEED = 0
OUT = os.path.join(ROOT, "results/audit")
D = load_all()

aln = Align.PairwiseAligner()
aln.mode = "global"
aln.match_score, aln.mismatch_score = 1, 0
aln.open_gap_score, aln.extend_gap_score = -1, -0.5
aln.end_gap_score = 0


def ident_matrix(seqs):
    n = len(seqs)
    M = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            v = max(aln.score(seqs[i], seqs[j]), 0) / min(len(seqs[i]), len(seqs[j]))
            M[i, j] = M[j, i] = v
    return M


def cluster(M, thr):
    n = M.shape[0]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    ii, jj = np.where(np.triu(M, 1) >= thr)
    for a, b in zip(ii, jj):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    roots = {}
    return np.array([roots.setdefault(find(i), len(roots)) for i in range(n)])


def run(X, y, splits, name):
    m = {k: [] for k in ("MCC", "ACC", "AUC", "Sn", "Sp")}
    for tr, te in splits:
        if len(np.unique(y[te])) < 2:
            continue
        clf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1).fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        yh = (p >= 0.5).astype(int)
        m["MCC"].append(matthews_corrcoef(y[te], yh))
        m["ACC"].append(accuracy_score(y[te], yh))
        m["AUC"].append(roc_auc_score(y[te], p))
        m["Sn"].append(recall_score(y[te], yh, pos_label=1))
        m["Sp"].append(recall_score(y[te], yh, pos_label=0))
    out = {k: (float(np.mean(v)), float(np.std(v))) for k, v in m.items()}
    print(f"      {name:34s} " + "  ".join(f"{k} {out[k][0]:.3f}±{out[k][1]:.3f}"
                                           for k in ("MCC", "ACC", "AUC", "Sn", "Sp")))
    return out


res = {}
for title, key in [("LAYER 1  ADP vs non-ADP", "L1tr"), ("LAYER 2  T1D vs T2D", "L2tr")]:
    seqs, y = xy(D[key])
    X = np.hstack([f_aac(seqs), f_dpc(seqs), f_length(seqs)])
    print("=" * 116)
    print(f"{title}   n={len(y)}   features = AAC(20) + DPC(400) + length(1), RandomForest")
    print("=" * 116)
    M = ident_matrix(seqs)
    res[key] = {}

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    print("   [i] RANDOM 10-fold CV  (what the mother paper reports)")
    res[key]["random"] = run(X, y, list(skf.split(X, y)), "random split")

    for thr in (0.9, 0.7, 0.5):
        g = cluster(M, thr)
        nclu = len(np.unique(g))
        sgk = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
        print(f"   [ii] HOMOLOGY-AWARE CV, clusters at >={thr:.1f} identity  "
              f"({nclu} clusters for {len(seqs)} peptides)")
        res[key][f"cluster@{thr}"] = run(X, y, list(sgk.split(X, y, groups=g)),
                                         f"cluster split @{thr:.1f}")
    print()

json.dump(res, open(os.path.join(OUT, "homology_aware_cv.json"), "w"), indent=2)
print(f"[saved] {OUT}/homology_aware_cv.json")
