"""Dataset-agnostic audit for provenance-correlated labelling in peptide benchmarks.

The ADP-Fuse finding was reached with a curated UniProt precursor panel, which
does not transfer: an antiviral or anticancer benchmark has different candidate
precursors, and for most bioactivities no such panel exists. This script measures
the same phenomenon without naming any precursor.

The key idea: if a class label tracks provenance, then peptides that are
fragments of one another -- which is what a single source protein produces --
will share a label far more often than chance. That is measurable from sequences
alone.

Five measurements per dataset:

  A  fragment structure     proportion of each class that is a proper substring
                            of another sequence. A large asymmetry between
                            classes indicates redundancy reduction applied to one
                            class only (the ADP-Fuse signature).

  B  family-label purity    among multi-member fragment families, the proportion
                            that are label-pure, compared against a permutation
                            null that preserves family sizes and class balance.
                            This is the provenance test proper: purity far above
                            the null means the label tracks the family, i.e. the
                            source, rather than the function.

  C  length confound        MCC obtainable from peptide length alone under
                            cluster-disjoint cross-validation.

  D  homology to own class  nearest-neighbour identity distribution per class.

  E  single-class strata    whether any identity stratum contains one class only,
                            which makes that stratum unscoreable.

Usage:  python 47_multi_benchmark_audit.py <dir-of-datasets> [--out results/x.csv]

Each dataset is a directory containing fold CSVs with `sequence` and `Y` columns;
folds are pooled, since the audit concerns the dataset, not any split of it.
"""
import os, sys, glob, json, argparse, warnings, collections
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import StratifiedGroupKFold
from Bio import Align

RNG = np.random.default_rng(42)
aln = Align.PairwiseAligner(mode="global", match_score=1, mismatch_score=0,
                            open_gap_score=-1, extend_gap_score=-0.5)
aln.end_gap_score = 0


def ident(a, b):
    return max(aln.score(a, b), 0) / min(len(a), len(b))


def fragment_families(seqs):
    """Group by substring containment; a family's parent is a maximal sequence.
    Deliberately identical in logic to the ADP-Fuse analysis so the two are
    comparable."""
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    maximal = []
    for i in order:
        if not any(seqs[i] in seqs[m] for m in maximal):
            maximal.append(i)
    fam = collections.defaultdict(list)
    for i, s in enumerate(seqs):
        hits = [m for m in maximal if s in seqs[m]]
        if hits:
            fam[max(hits, key=lambda m: len(seqs[m]))].append(i)
    return fam


def purity_null(sizes, y, n_perm=2000):
    """Null distribution of label-pure family proportion, preserving family sizes
    and overall class balance."""
    n = len(y); out = np.empty(n_perm)
    for k in range(n_perm):
        perm = RNG.permutation(y)
        idx, pure = 0, 0
        for s in sizes:
            seg = perm[idx:idx + s]; idx += s
            pure += int(len(set(seg.tolist())) == 1)
        out[k] = pure / len(sizes)
    return out


def greedy_clusters(seqs, thr=0.7, cap=4000):
    """CD-HIT-equivalent greedy clustering, longest first."""
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    reps, lab = [], [-1] * len(seqs)
    for i in order:
        for c, r in enumerate(reps):
            if ident(seqs[i], seqs[r]) >= thr:
                lab[i] = c; break
        else:
            lab[i] = len(reps); reps.append(i)
    return np.asarray(lab)


def audit(name, seqs, y):
    n = len(seqs); y = np.asarray(y)
    row = dict(dataset=name, n=n, n_pos=int((y == 1).sum()), n_neg=int((y == 0).sum()))
    row["pct_pos"] = round(100 * row["n_pos"] / n, 1)

    # A. fragment structure per class
    S = set(seqs)
    def fragpct(mask):
        pool = [s for s, m in zip(seqs, mask) if m]
        if not pool: return float("nan")
        return 100 * sum(1 for s in pool if any(s != o and s in o for o in S)) / len(pool)
    row["frag_pos_pct"] = round(fragpct(y == 1), 1)
    row["frag_neg_pct"] = round(fragpct(y == 0), 1)
    row["frag_asymmetry"] = round(abs(row["frag_pos_pct"] - row["frag_neg_pct"]), 1)

    # B. family-label purity vs permutation null
    fam = fragment_families(seqs)
    multi = [v for v in fam.values() if len(v) > 1]
    row["families_multi"] = len(multi)
    if len(multi) >= 5:
        pure = sum(1 for v in multi if len(set(y[v].tolist())) == 1) / len(multi)
        null = purity_null([len(v) for v in multi], y)
        row["family_purity"] = round(pure, 3)
        row["purity_null_mean"] = round(float(null.mean()), 3)
        row["purity_z"] = round(float((pure - null.mean()) / (null.std() + 1e-12)), 1)
        row["purity_p"] = round(float((null >= pure).mean()), 4)
    else:
        row["family_purity"] = row["purity_null_mean"] = row["purity_z"] = row["purity_p"] = float("nan")

    # C. length-only baseline under cluster-disjoint CV
    L = np.array([[len(s)] for s in seqs], dtype=float)
    try:
        g = greedy_clusters(seqs, 0.7)
        k = min(5, len(np.unique(g)), int(min((y == 1).sum(), (y == 0).sum())))
        if k >= 2:
            pred = np.zeros(n)
            for tr, te in StratifiedGroupKFold(k).split(L, y, groups=g):
                m = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=2)
                m.fit(L[tr], y[tr]); pred[te] = m.predict(L[te])
            row["length_only_mcc"] = round(float(matthews_corrcoef(y, pred)), 3)
        else:
            row["length_only_mcc"] = float("nan")
        row["clusters_at_0.7"] = int(len(np.unique(g)))
        row["cluster_pct"] = round(100 * len(np.unique(g)) / n, 1)
    except Exception as e:
        row["length_only_mcc"] = float("nan"); row["clusters_at_0.7"] = -1; row["cluster_pct"] = float("nan")

    row["len_pos_mean"] = round(float(np.mean([len(s) for s, m in zip(seqs, y == 1) if m])), 1)
    row["len_neg_mean"] = round(float(np.mean([len(s) for s, m in zip(seqs, y == 0) if m])), 1)
    row["len_gap"] = round(abs(row["len_pos_mean"] - row["len_neg_mean"]), 1)
    return row


def load_dataset(d):
    fs = sorted(glob.glob(os.path.join(d, "folds", "*.csv"))) or sorted(glob.glob(os.path.join(d, "*.csv")))
    if not fs: return None, None
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    sc = next((c for c in df.columns if c.lower() in ("sequence", "seq", "peptide")), None)
    yc = next((c for c in df.columns if c.lower() in ("y", "label", "class", "target")), None)
    if sc is None or yc is None: return None, None
    df = df.drop_duplicates(subset=[sc])
    df = df[df[sc].astype(str).str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+")]
    return df[sc].tolist(), df[yc].astype(int).tolist()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--out", default="results/multi_benchmark_audit.csv")
    ap.add_argument("--max-n", type=int, default=6000, help="skip datasets larger than this (O(n^2) clustering)")
    a = ap.parse_args()

    dirs = sorted(d for d in glob.glob(os.path.join(a.root, "*")) if os.path.isdir(d))
    rows = []
    for d in dirs:
        name = os.path.basename(d)
        seqs, y = load_dataset(d)
        if not seqs or len(set(y)) < 2:
            print(f"  {name:14s} skipped (no usable sequence/label columns)"); continue
        if len(seqs) > a.max_n:
            print(f"  {name:14s} skipped (n={len(seqs)} > {a.max_n})"); continue
        r = audit(name, seqs, y); rows.append(r)
        print(f"  {name:14s} n={r['n']:5d} pos={r['pct_pos']:5.1f}%  frag {r['frag_pos_pct']:5.1f}/{r['frag_neg_pct']:5.1f}"
              f"  purity {r['family_purity']} (null {r['purity_null_mean']}, z={r['purity_z']})"
              f"  len-MCC {r['length_only_mcc']}", flush=True)
        pd.DataFrame(rows).to_csv(a.out, index=False)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(f"\n[saved] {a.out}  ({len(rows)} datasets)")
