"""Phases 7-9 - deep baselines and candidate Transformer architectures, all
evaluated under the identical partition protocols.

Inner validation for early stopping is split off from each training fold by
CLUSTER, so early stopping never sees a homologue of the fold's held-out data.

TRAINING DATA ONLY.  The independent test files are never opened here.
"""
import os, sys, json, pickle, time, warnings
import numpy as np
import torch
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import descriptors as ds
import models as M
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (matthews_corrcoef, accuracy_score, roc_auc_score,
                             average_precision_score, f1_score, recall_score,
                             balanced_accuracy_score)

SEED = 0
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"device: {DEV}", flush=True)

BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
ESM = pickle.load(open(os.path.join(ROOT, "artifacts/esm_esm2_t33_650M_UR50D.pkl"), "rb"))
EDIM = ESM["dim"]
PARTITIONS = ["random", "greedy0.9", "greedy0.7", "greedy0.5"]
BATCH = 64
CKPT = os.path.join(ROOT, "results/deep_models_partial.csv")

import pandas as pd
DONE, PRIOR = set(), []
if os.path.exists(CKPT):
    _d = pd.read_csv(CKPT)
    PRIOR = _d.to_dict("records")
    DONE = {(r["layer"], r["partition"], r["model"]) for r in PRIOR}
    print(f"resuming: {len(DONE)} cells already computed", flush=True)


def checkpoint(row):
    """Append one completed cell immediately, so a crash loses at most one cell."""
    hdr = not os.path.exists(CKPT)
    pd.DataFrame([row]).to_csv(CKPT, mode="a", header=hdr, index=False)


def metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    return dict(MCC=matthews_corrcoef(y, yh), ACC=accuracy_score(y, yh),
                BACC=balanced_accuracy_score(y, yh),
                AUC=roc_auc_score(y, p) if len(set(y.tolist())) > 1 else np.nan,
                PRAUC=average_precision_score(y, p) if len(set(y.tolist())) > 1 else np.nan,
                F1=f1_score(y, yh, zero_division=0),
                Sn=recall_score(y, yh, pos_label=1, zero_division=0),
                Sp=recall_score(y, yh, pos_label=0, zero_division=0))


def batches(tensors, y, idx, bs, shuffle):
    idx = np.array(idx)
    if shuffle:
        idx = np.random.permutation(idx)
    out = []
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        out.append([t[b] for t in tensors] + [y[b]])
    return out


def run_layer(layer):
    B = BENCH[layer]
    seqs, y = B["train_seq"], B["y_train"]
    n = len(seqs)

    # --- fixed tensors ---
    tok = torch.tensor(M.encode(seqs))
    emean = torch.tensor(np.stack([ESM["mean"][s] for s in seqs]))
    maxlen = M.MAXLEN
    per = np.zeros((n, maxlen, EDIM), dtype=np.float32)
    msk = np.ones((n, maxlen), dtype=bool)
    for i, s in enumerate(seqs):
        r = ESM["per_res"][s].astype(np.float32)
        L = min(len(s), maxlen)
        per[i, :L] = r[:L]
        msk[i, :L] = False
    per_t, msk_t = torch.tensor(per), torch.tensor(msk)
    pc = ds.physchem(seqs)
    pc = (pc - pc.mean(0)) / (pc.std(0) + 1e-8)
    pc_t = torch.tensor(pc.astype(np.float32))
    yt = torch.tensor(y)

    SPECS = {
        # deep baselines on raw residues
        "CNN":            ("tok", lambda: M.CNN()),
        "BiLSTM":         ("tok", lambda: M.BiLSTM()),
        "CNN-BiLSTM":     ("tok", lambda: M.CNNBiLSTM()),
        "Attn-BiLSTM":    ("tok", lambda: M.BiLSTM(attn=True)),
        # candidate architectures
        "A_Transformer":  ("tok", lambda: M.ScratchTransformer()),
        "B_CNN+Transf":   ("tok", lambda: M.ScratchTransformer(conv=True)),
        "C_pLM+MLP":      ("emean", lambda: M.PLMHead(EDIM)),
        "D_pLM+Transf":   ("per", lambda: M.PLMTransformer(EDIM)),
        "F_pLM+PhysChem": ("emean_pc", lambda: M.PLMHead(EDIM, extra=pc.shape[1])),
    }

    rows = []
    for part in PARTITIONS:
        folds = B["folds"][part]
        groups = B["clusters_train"][("greedy", 0.7)]
        for mname, (kind, mk) in SPECS.items():
            if (layer, part, mname) in DONE:
                print(f"  [{layer} {part:10s}] {mname:<16s} (cached)", flush=True)
                continue
            t0 = time.time()
            fold_m, fold_p, fold_y = [], [], []
            for fi, (tr, te) in enumerate(folds):
                tr = np.array(tr); te = np.array(te)
                gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
                a, b = next(gss.split(tr, y[tr], groups=groups[tr]))
                tr_i, va_i = tr[a], tr[b]
                if len(set(y[va_i].tolist())) < 2:
                    tr_i, va_i = tr[:int(.85 * len(tr))], tr[int(.85 * len(tr)):]
                pw = max((y[tr_i] == 0).sum() / max((y[tr_i] == 1).sum(), 1), 1e-3)

                if kind == "tok":
                    T = [tok]
                elif kind == "emean":
                    T = [emean]
                elif kind == "emean_pc":
                    T = [emean, pc_t]
                else:
                    T = [per_t, msk_t]

                p, yy, _, _, _ = M.train_eval(
                    mk,
                    batches(T, yt, tr_i, BATCH, True),
                    batches(T, yt, va_i, 128, False),
                    batches(T, yt, te, 128, False),
                    pw, DEV, epochs=50, patience=8, seed=SEED)
                fold_m.append(metrics(yy, p))
                fold_p.append(p); fold_y.append(yy)
            a = {k: (float(np.nanmean([r[k] for r in fold_m])),
                     float(np.nanstd([r[k] for r in fold_m]))) for k in fold_m[0]}
            row = dict(layer=layer, partition=part, model=mname,
                       **{k: v[0] for k, v in a.items()},
                       **{k + "_sd": v[1] for k, v in a.items()})
            rows.append(row)
            checkpoint(row)
            print(f"  [{layer} {part:10s}] {mname:<16s} MCC {a['MCC'][0]:.3f}±{a['MCC'][1]:.3f}"
                  f"  AUC {a['AUC'][0]:.3f}  PRAUC {a['PRAUC'][0]:.3f}  ({time.time()-t0:.0f}s)",
                  flush=True)
    return rows


all_rows = []
for layer in ("layer1", "layer2"):
    print(f"\n{'='*112}\n{layer}\n{'='*112}", flush=True)
    all_rows += run_layer(layer)

df = pd.DataFrame(PRIOR + all_rows).drop_duplicates(
    subset=["layer", "partition", "model"], keep="last")
df.to_csv(os.path.join(ROOT, "results/deep_models.csv"), index=False)
print(f"\n[saved] results/deep_models.csv ({len(df)} rows)")
