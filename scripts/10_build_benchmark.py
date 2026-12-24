"""Build the corrected benchmark: homology clusters, cluster-disjoint CV folds,
length-matched control sets, and per-peptide metadata.

Two evaluation tracks
---------------------
Track A (comparability)  train on the original training file, evaluate ONCE on
                         the original independent file, as ADP-Fuse did.
Track B (generalisation) cluster-grouped CV inside the training file only.
                         All development, selection and tuning happen here.

Clustering.  Two algorithms are produced.  `greedy` is CD-HIT's incremental
greedy algorithm (longest-first; a sequence joins a cluster only if it is within
threshold of that cluster's REPRESENTATIVE) and is the primary protocol, since
it is what the peptide literature means by "CD-HIT at X%".  `single` is
single-linkage, reported as a conservative bound; it chains, and at 0.5 it
collapses the data far more aggressively.

The independent files are read here only to record cluster membership and each
test peptide's identity to the training set -- properties of the data, not of
any model.  Those values stratify the final locked evaluation; they never select,
tune, or threshold anything.
"""
import os, sys, json, pickle
import numpy as np
from Bio import Align
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_all, ROOT

SEED = 0
rng = np.random.default_rng(SEED)
OUT = os.path.join(ROOT, "artifacts")
os.makedirs(OUT, exist_ok=True)
D = load_all()

aln = Align.PairwiseAligner()
aln.mode = "global"
aln.match_score, aln.mismatch_score = 1, 0
aln.open_gap_score, aln.extend_gap_score = -1, -0.5
aln.end_gap_score = 0


def ident(a, b):
    return max(aln.score(a, b), 0) / min(len(a), len(b))


def full_matrix(seqs):
    n = len(seqs)
    M = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            M[i, j] = M[j, i] = ident(seqs[i], seqs[j])
    np.fill_diagonal(M, 1.0)
    return M


def single_linkage(M, thr):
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


def greedy_cdhit(M, seqs, thr):
    """CD-HIT incremental greedy clustering: process longest first; a sequence
    joins the first representative it is within `thr` of, else becomes a new one."""
    order = np.argsort([-len(s) for s in seqs], kind="stable")
    reps, lab = [], np.full(len(seqs), -1, dtype=int)
    for i in order:
        placed = False
        for c, r in enumerate(reps):
            if M[i, r] >= thr:
                lab[i] = c
                placed = True
                break
        if not placed:
            lab[i] = len(reps)
            reps.append(int(i))
    return lab


BENCH = {}
for layer, trk, ink in (("layer1", "L1tr", "L1ind"), ("layer2", "L2tr", "L2ind")):
    tr, ind = D[trk], D[ink]
    tr_seq = [s for _, s in tr]
    ind_seq = [s for _, s in ind]
    y_tr = np.array([1 if i.startswith("Positive") else 0 for i, _ in tr])
    y_ind = np.array([1 if i.startswith("Positive") else 0 for i, _ in ind])
    n_tr = len(tr_seq)
    print("=" * 104)
    print(f"{layer}:  train n={n_tr} (pos {y_tr.sum()})   independent n={len(ind_seq)} (pos {y_ind.sum()})")

    all_seq = tr_seq + ind_seq
    M_all = full_matrix(all_seq)

    clusters = {}
    for algo, fn in (("greedy", greedy_cdhit), ("single", None)):
        for thr in (0.5, 0.7, 0.9):
            g = (greedy_cdhit(M_all, all_seq, thr) if algo == "greedy"
                 else single_linkage(M_all, thr))
            clusters[(algo, thr)] = g
            gt, gi = g[:n_tr], g[n_tr:]
            seen = set(gt.tolist())
            novel_frac = float(np.mean([c not in seen for c in gi]))
            print(f"   {algo:6s} @{thr:.1f}: {len(set(g.tolist())):5d} clusters | "
                  f"train {len(seen):5d} | test peptides in unseen clusters {100*novel_frac:5.1f}%")

    M_cross = M_all[:n_tr, n_tr:]
    nn_ind = M_cross.max(axis=0)
    nn_ind_arg = M_cross.argmax(axis=0)
    M_tr = M_all[:n_tr, :n_tr].copy()
    np.fill_diagonal(M_tr, -1)
    nn_tr = M_tr.max(axis=1)

    folds = {}
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    folds["random"] = [(a.tolist(), b.tolist()) for a, b in skf.split(tr_seq, y_tr)]
    for (algo, thr), g_all in clusters.items():
        g = g_all[:n_tr]
        n_g = len(set(g.tolist()))
        k = min(10, n_g)
        if k < 3:
            continue
        sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=SEED)
        f = [(a.tolist(), b.tolist()) for a, b in sgk.split(tr_seq, y_tr, groups=g)]
        f = [(a, b) for a, b in f if len(set(y_tr[b].tolist())) == 2]
        folds[f"{algo}{thr}"] = f
    print("   CV folds: " + ", ".join(f"{k}={len(v)}" for k, v in folds.items()))

    # length-matched negative control (training set only, +/-1 residue, 1:1)
    Ltr = np.array([len(s) for s in tr_seq])
    pos_i, neg_i = np.where(y_tr == 1)[0], np.where(y_tr == 0)[0]
    used, pairs = set(), []
    for p in rng.permutation(pos_i):
        cand = [q for q in neg_i if q not in used and abs(Ltr[q] - Ltr[p]) <= 1]
        if cand:
            q = int(rng.choice(cand))
            used.add(q)
            pairs.append((int(p), q))
    lm = np.array(sorted([p for p, _ in pairs] + [q for _, q in pairs]))
    print(f"   length-matched control: {len(pairs)} pairs -> n={len(lm)}  "
          f"(mean len pos {Ltr[[p for p,_ in pairs]].mean():.2f} vs neg {Ltr[[q for _,q in pairs]].mean():.2f})")

    BENCH[layer] = dict(
        train_ids=[i for i, _ in tr], train_seq=tr_seq, y_train=y_tr,
        ind_ids=[i for i, _ in ind], ind_seq=ind_seq, y_ind=y_ind,
        clusters_train={k: v[:n_tr] for k, v in clusters.items()},
        clusters_ind={k: v[n_tr:] for k, v in clusters.items()},
        nn_ident_ind=nn_ind, nn_ident_ind_arg=nn_ind_arg, nn_ident_train=nn_tr,
        M_train=M_all[:n_tr, :n_tr], M_cross=M_cross,
        folds=folds, length_matched_train_idx=lm,
    )

pickle.dump(BENCH, open(os.path.join(OUT, "benchmark.pkl"), "wb"))
print("\n[saved] artifacts/benchmark.pkl")

print("\n" + "=" * 104)
print("PRE-REGISTERED independent-test homology strata (stratify the final locked evaluation only)")
print("=" * 104)
strata = [(0.0, 0.5, "novel     <0.5"), (0.5, 0.7, "remote  0.5-0.7"),
          (0.7, 0.9, "similar 0.7-0.9"), (0.9, 1.01, "near-dup  >=0.9")]
for layer in BENCH:
    nn, y = BENCH[layer]["nn_ident_ind"], BENCH[layer]["y_ind"]
    print(f"\n   {layer}")
    for lo, hi, name in strata:
        m = (nn >= lo) & (nn < hi)
        if m.sum():
            print(f"      {name}: n={m.sum():4d}   pos {int(y[m].sum()):4d}   neg {int((1-y[m]).sum()):4d}"
                  f"   P(pos|stratum) = {y[m].mean():.3f}")
    print(f"      -> homology stratum and label are strongly dependent; a nearest-neighbour")
    print(f"         lookup is therefore a mandatory baseline (script 12).")
