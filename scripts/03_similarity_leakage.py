"""Phase 4 - sequence-similarity / homology-leakage audit (mandatory).

Identity definition: semi-global (free end-gap) alignment, match=1, mismatch=0,
gap open -1, gap extend -0.5; identity = matches / len(shorter sequence).
This is the CD-HIT convention (shorter sequence as denominator).

The independent-test files ARE read here. That is the one use the test-set lock
permits and in fact requires: measuring whether the test set is genuinely
independent. No model is fitted and no selection decision is made from these numbers.
"""
import os, sys, json, pickle, time
import numpy as np
from Bio import Align
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_all, ROOT

OUT = os.path.join(ROOT, "results/audit")
os.makedirs(OUT, exist_ok=True)
D = load_all()

aln = Align.PairwiseAligner()
aln.mode = "global"
aln.match_score, aln.mismatch_score = 1, 0
aln.open_gap_score, aln.extend_gap_score = -1, -0.5
aln.end_gap_score = 0  # free end gaps -> semi-global


def identity(a, b):
    return max(aln.score(a, b), 0) / min(len(a), len(b))


def matrix(A, B, self_=False):
    M = np.zeros((len(A), len(B)), dtype=np.float32)
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            M[i, j] = identity(a, b)
    if self_:
        np.fill_diagonal(M, -1.0)
    return M


def sub(k, cls):
    return [(i, s) for i, s in D[k] if i.startswith(cls)]


THR = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
report = {}


def describe(M, rows, cols, tag, note=""):
    """M[i,j] = identity(train_i, test_j). Column-wise max = nearest train neighbour."""
    nn = M.max(axis=0)
    arg = M.argmax(axis=0)
    print(f"\n   {tag}   {note}")
    print(f"      pairs {M.shape[0]}x{M.shape[1]}   nearest-neighbour identity of each QUERY to the REFERENCE set:")
    print(f"      mean {nn.mean():.3f}   median {np.median(nn):.3f}   sd {nn.std():.3f}   "
          f"min {nn.min():.3f}   max {nn.max():.3f}")
    line = "      above threshold: " + "  ".join(
        f">={t:.1f}: {100*np.mean(nn >= t):5.1f}%" for t in THR)
    print(line)
    report[tag] = dict(n_ref=M.shape[0], n_query=M.shape[1],
                       nn_mean=float(nn.mean()), nn_median=float(np.median(nn)),
                       nn_max=float(nn.max()),
                       frac_above={f"{t}": float(np.mean(nn >= t)) for t in THR})
    return nn, arg


print("=" * 110)
print("A.  INTERNAL REDUNDANCY OF THE TRAINING SETS  (nearest neighbour within the same split)")
print("=" * 110)
t0 = time.time()
for tag, recs in [("L1-train ADP", sub("L1tr", "Positive")),
                  ("L1-train non-ADP", sub("L1tr", "Negative")),
                  ("L2-train T1D", sub("L2tr", "Positive")),
                  ("L2-train T2D", sub("L2tr", "Negative"))]:
    ids = [i for i, _ in recs]
    seqs = [s for _, s in recs]
    M = matrix(seqs, seqs, self_=True)
    describe(M, ids, ids, f"self::{tag}", "(diagonal excluded)")

print("\n" + "=" * 110)
print("B.  TRAIN -> INDEPENDENT-TEST HOMOLOGY  (is the independent set genuinely independent?)")
print("=" * 110)
jobs = [("L1 ADP: train -> ind", sub("L1tr", "Positive"), sub("L1ind", "Positive")),
        ("L1 non-ADP: train -> ind", sub("L1tr", "Negative"), sub("L1ind", "Negative")),
        ("L1 ALL: train -> ind", D["L1tr"], D["L1ind"]),
        ("L2 T1D: train -> ind", sub("L2tr", "Positive"), sub("L2ind", "Positive")),
        ("L2 T2D: train -> ind", sub("L2tr", "Negative"), sub("L2ind", "Negative")),
        ("L2 ALL: train -> ind", D["L2tr"], D["L2ind"])]
store = {}
for tag, A, B in jobs:
    M = matrix([s for _, s in A], [s for _, s in B])
    nn, arg = describe(M, [i for i, _ in A], [i for i, _ in B], f"trn->ind::{tag}")
    store[tag] = (M, A, B, nn, arg)

print("\n" + "=" * 110)
print("C.  CLOSEST TRAINING NEIGHBOUR FOR THE MOST HOMOLOGOUS TEST SEQUENCES")
print("=" * 110)
examples = {}
for tag in ("L1 ADP: train -> ind", "L2 T1D: train -> ind", "L1 non-ADP: train -> ind"):
    M, A, B, nn, arg = store[tag]
    order = np.argsort(-nn)[:12]
    print(f"\n   {tag}")
    print(f"      {'ident':>6s}  {'test sequence':<42s} {'closest training sequence':<42s}")
    ex = []
    for j in order:
        ti, ts = B[j]
        ri, rs = A[arg[j]]
        print(f"      {nn[j]:6.3f}  {ts:<42s} {rs:<42s}")
        ex.append(dict(identity=float(nn[j]), test_id=ti, test_seq=ts,
                       train_id=ri, train_seq=rs))
    examples[tag] = ex

print("\n" + "=" * 110)
print("D.  SINGLE-LINKAGE CLUSTERING OF THE FULL ADP UNIVERSE (877 peptides)")
print("     -> effective independent sample size at each identity threshold")
print("=" * 110)
adp = [(i + "|" + k, s) for k in ("L1tr", "L1ind")
       for i, s in D[k] if i.startswith("Positive")]
seqs = [s for _, s in adp]
M = matrix(seqs, seqs, self_=True)


def n_clusters(M, thr):
    n = M.shape[0]
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    ii, jj = np.where(M >= thr)
    for a, b in zip(ii, jj):
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    return len(set(find(i) for i in range(n)))


print(f"   n peptides = {len(seqs)}")
for t in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0]:
    c = n_clusters(M, t)
    print(f"      identity >= {t:.2f}  ->  {c:4d} single-linkage clusters "
          f"({100*c/len(seqs):5.1f}% of the nominal sample size)")
    report[f"adp_clusters@{t}"] = c

report["examples"] = examples
json.dump(report, open(os.path.join(OUT, "similarity_leakage.json"), "w"), indent=2)
print(f"\n[saved] {OUT}/similarity_leakage.json   ({time.time()-t0:.0f}s)")
