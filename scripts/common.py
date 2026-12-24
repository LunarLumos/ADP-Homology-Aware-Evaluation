"""Shared I/O + featurisation for the ADP-Transformer project.

Dataset provenance: ADP-Fuse (Basith et al., Comput Biol Med 165:107386, 2023).
  Layer 1 : ADP  vs non-ADP        (Positive = antidiabetic peptide)
  Layer 2 : T1D  vs T2D  ADP       (Positive = type-1 ADP, Negative = type-2 ADP)

TEST-SET LOCK: functions here never fit anything. Independent-test files may be
loaded for parsing verification and for the mandated similarity/leakage audit only.
"""
import os, pickle
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = {
    "L1tr":  os.path.join(ROOT, "dataset/Training/Layer1_training.txt"),
    "L2tr":  os.path.join(ROOT, "dataset/Training/Layer2_training.txt"),
    "L1ind": os.path.join(ROOT, "dataset/Independent_Testing/L1_Ind.txt"),
    "L2ind": os.path.join(ROOT, "dataset/Independent_Testing/L2_Ind.txt"),
}
AA = "ACDEFGHIKLMNPQRSTVWY"
STD = set(AA)


def parse_fasta(path):
    ids, seqs, cur, buf = [], [], None, []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur is not None:
                ids.append(cur); seqs.append("".join(buf))
            cur, buf = line[1:], []
        else:
            buf.append(line)
    if cur is not None:
        ids.append(cur); seqs.append("".join(buf))
    return list(zip(ids, seqs))


def load_all():
    return {k: parse_fasta(v) for k, v in FILES.items()}


def xy(recs):
    """-> (list[str] sequences, np.ndarray labels) with Positive == 1."""
    seqs = [s for _, s in recs]
    y = np.array([1 if i.startswith("Positive") else 0 for i, _ in recs])
    return seqs, y


# ---- descriptor blocks (used only as diagnostics / classical baselines) ----
def f_length(seqs):
    return np.array([[len(s)] for s in seqs], dtype=float)

def f_aac(seqs):
    return np.array([[s.count(a) / len(s) for a in AA] for s in seqs])

def f_counts(seqs):
    return np.array([[s.count(a) for a in AA] for s in seqs], dtype=float)

def f_dpc(seqs):
    idx = {a: i for i, a in enumerate(AA)}
    X = np.zeros((len(seqs), 400))
    for r, s in enumerate(seqs):
        n = max(len(s) - 1, 1)
        for i in range(len(s) - 1):
            X[r, idx[s[i]] * 20 + idx[s[i + 1]]] += 1
        X[r] /= n
    return X
