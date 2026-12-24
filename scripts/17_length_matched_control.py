"""Phase 19 control - does any signal survive when length carries no information?

The audit showed peptide length alone reaches MCC ~0.73 (layer 1). This script
repeats the model comparison on a subset in which each positive is paired with a
negative of EXACTLY the same length, so the length cue is removed by construction
rather than by adjustment.

Two design details matter, and both were found by the length-only baseline
failing its own sanity check:
  * a +/-1 residue tolerance was not tight enough -- gradient boosting still
    reached MCC 0.43 on length alone, so the tolerance is zero;
  * matched pairs must stay in the same fold, otherwise the model learns
    "length L -> positive" from one member and mispredicts the other, which
    drove the length-only baseline to MCC -0.45 instead of 0.
With both fixed, length scores exactly MCC 0.000 / AUC 0.500, which is the
evidence that the control is sound.

Three representations are compared on the same folds:
  length            must collapse to chance -- a check that the matching worked
  classical         AAC + DPC + CTD + PseAAC + physicochemical
  ESM-2 (frozen)    650M mean-pooled embeddings

TRAINING DATA ONLY.
"""
import os, sys, json, pickle, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import descriptors as ds
import stats as S
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier

SEED = 0
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
ESM = pickle.load(open(os.path.join(ROOT, "artifacts/esm_esm2_t33_650M_UR50D.pkl"), "rb"))
OUT = os.path.join(ROOT, "results")

MODELS = {
    "LGBM": lambda: LGBMClassifier(n_estimators=250, learning_rate=0.08, num_leaves=31,
                                   random_state=SEED, n_jobs=-1, verbose=-1),
    "LR": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000,
                                                                    random_state=SEED)),
}

def exact_length_match(seqs_all, y_all, seed=SEED):
    """Pair each positive with a distinct negative of EXACTLY the same length.

    An earlier version allowed +/-1 residue. That tolerance left enough residual
    structure for a gradient-boosted model on length alone to reach MCC 0.43,
    which would have invalidated the control, so the tolerance is now zero and
    the length-only baseline is used as the check that it worked.
    """
    rng = np.random.default_rng(seed)
    L = np.array([len(s) for s in seqs_all])
    pos = np.where(y_all == 1)[0]
    by_len = {}
    for q in np.where(y_all == 0)[0]:
        by_len.setdefault(L[q], []).append(int(q))
    for v in by_len.values():
        rng.shuffle(v)
    keep, pair_of = [], {}
    for k, p in enumerate(rng.permutation(pos)):
        pool = by_len.get(L[p])
        if pool:
            q = pool.pop()
            keep += [int(p), q]
            pair_of[int(p)] = pair_of[q] = k
    keep = np.array(sorted(keep))
    return keep, np.array([pair_of[int(i)] for i in keep])


rows = []
for layer in ("layer1", "layer2"):
    B = BENCH[layer]
    seqs_all, y_all = B["train_seq"], B["y_train"]
    idx, pair_id = exact_length_match(seqs_all, y_all)
    seqs = [seqs_all[i] for i in idx]
    y = y_all[idx]
    clus = B["clusters_train"][("greedy", 0.7)][idx]
    # A matched pair must never straddle a fold: if one member trains and the other
    # tests, the model learns "length L -> positive" and then mispredicts its partner,
    # which drives the length-only baseline to a large NEGATIVE MCC instead of zero.
    # Groups therefore merge pair links with homology-cluster links.
    parent = list(range(len(idx)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    first = {}
    for i, pid in enumerate(pair_id):
        if pid in first:
            union(first[pid], i)
        else:
            first[pid] = i
    firstc = {}
    for i, c in enumerate(clus):
        c = int(c)
        if c in firstc:
            union(firstc[c], i)
        else:
            firstc[c] = i
    roots = {}
    groups = np.array([roots.setdefault(find(i), len(roots)) for i in range(len(idx))])
    pair_groups = np.array([int(p) for p in pair_id])
    L = np.array([len(s) for s in seqs])

    print(f"\n{'='*112}")
    print(f"{layer}  length-matched control:  n={len(y)}  pos={int(y.sum())}  neg={int((1-y).sum())}")
    print(f"   mean length  pos {L[y==1].mean():.2f}  neg {L[y==0].mean():.2f}   "
          f"(full training set: pos "
          f"{np.mean([len(s) for s,t in zip(seqs_all,y_all) if t==1]):.2f}  neg "
          f"{np.mean([len(s) for s,t in zip(seqs_all,y_all) if t==0]):.2f})")
    from scipy.stats import mannwhitneyu
    u = mannwhitneyu(L[y == 1], L[y == 0])
    print(f"   length difference after matching: Mann-Whitney p = {u.pvalue:.3f} "
          f"({'no residual length signal' if u.pvalue > 0.05 else 'RESIDUAL LENGTH SIGNAL'})")
    print("=" * 112)

    blocks = {
        "LENGTH": ds.length(seqs),
        "classical": np.hstack([ds.aac(seqs), ds.dpc(seqs), ds.ctd(seqs),
                                ds.pseaac(seqs), ds.physchem(seqs)]),
        "ESM2-650M": np.stack([ESM["mean"][s] for s in seqs]),
    }

    for part in ("random", "cluster0.7"):
        if part == "random":
            # random with respect to peptides, but matched pairs stay together
            folds = list(StratifiedGroupKFold(10, shuffle=True, random_state=SEED)
                         .split(seqs, y, groups=pair_groups))
            folds = [(a, b) for a, b in folds if len(set(y[b].tolist())) == 2]
        else:
            k = min(10, len(set(groups.tolist())))
            folds = list(StratifiedGroupKFold(k, shuffle=True,
                                              random_state=SEED).split(seqs, y, groups=groups))
            folds = [(a, b) for a, b in folds if len(set(y[b].tolist())) == 2]
        print(f"\n   [{part}]  {len(folds)} folds, {len(set((pair_groups if part=='random' else groups).tolist()))} groups")
        for bname, X in blocks.items():
            for mname, mk in MODELS.items():
                fm = []
                for tr, te in folds:
                    m = mk().fit(X[tr], y[tr])
                    fm.append(S.all_metrics(y[te], m.predict_proba(X[te])[:, 1]))
                agg = {k: float(np.nanmean([r[k] for r in fm])) for k in fm[0]}
                sd = {k: float(np.nanstd([r[k] for r in fm])) for k in fm[0]}
                rows.append(dict(layer=layer, partition=part, features=bname, model=mname,
                                 n=len(y), **agg, **{k + "_sd": v for k, v in sd.items()}))
                print(f"      {bname:<12s} {mname:<5s}  MCC {agg['MCC']:.3f}±{sd['MCC']:.3f}"
                      f"  ACC {agg['ACC']:.3f}  AUC {agg['AUC']:.3f}  PRAUC {agg['PRAUC']:.3f}")

pd.DataFrame(rows).to_csv(os.path.join(OUT, "length_matched_control.csv"), index=False)
print(f"\n[saved] results/length_matched_control.csv")

print("\n" + "=" * 112)
print("INTERPRETATION")
print("=" * 112)
df = pd.DataFrame(rows)
for layer in ("layer1", "layer2"):
    for part in ("random", "cluster0.7"):
        s = df[(df.layer == layer) & (df.partition == part)]
        if not len(s):
            continue
        ln = s[s.features == "LENGTH"].MCC.max()
        cl = s[s.features == "classical"].MCC.max()
        pl = s[s.features == "ESM2-650M"].MCC.max()
        print(f"  {layer} [{part:10s}]  length {ln:.3f}  |  classical {cl:.3f}  |  ESM-2 {pl:.3f}")
print("\n  Length must fall to ~0 for the matching to have worked. Whatever the other two")
print("  representations retain above that is signal that is not explained by peptide length.")
