"""Phase 18 - component ablation of the proposed architecture.

One component is removed at a time so that any performance change is
attributable.  Per Phase 8, a component that does not earn its place under the
primary (homology-aware) protocol is deleted before the manuscript is written.

TRAINING DATA ONLY.
"""
import os, sys, pickle, time, warnings
import numpy as np
import torch
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import descriptors as ds
import models as M
import stats as S
from sklearn.model_selection import GroupShuffleSplit

SEED = 0
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
ESM = pickle.load(open(os.path.join(ROOT, "artifacts/esm_esm2_t33_650M_UR50D.pkl"), "rb"))
EDIM = ESM["dim"]
PARTITIONS = ["random", "greedy0.7", "greedy0.5"]
BATCH = 64

ABLATIONS = {
    "Proposed (full)":        dict(),
    "- motif conv":           dict(use_conv=False),
    "- Transformer encoder":  dict(use_encoder=False),
    "- attention pooling":    dict(use_attnpool=False),
    "- physicochemical":      dict(use_physchem=False),
    "- pretrained pLM":       dict(use_plm=False),
    "- pLM - conv (scratch)": dict(use_plm=False, use_conv=False),
    "encoder only (minimal)": dict(use_conv=False, use_physchem=False),
}


def batches(T, y, idx, bs, shuffle):
    idx = np.array(idx)
    if shuffle:
        idx = np.random.permutation(idx)
    return [[t[idx[i:i + bs]] for t in T] + [y[idx[i:i + bs]]]
            for i in range(0, len(idx), bs)]


rows = []
for layer in ("layer1", "layer2"):
    B = BENCH[layer]
    seqs, y = B["train_seq"], B["y_train"]
    n = len(seqs)
    tok = torch.tensor(M.encode(seqs))
    per = np.zeros((n, M.MAXLEN, EDIM), dtype=np.float32)
    msk = np.ones((n, M.MAXLEN), dtype=bool)
    for i, s in enumerate(seqs):
        r = ESM["per_res"][s].astype(np.float32)
        L = min(len(s), M.MAXLEN)
        per[i, :L] = r[:L]
        msk[i, :L] = False
    per_t, msk_t = torch.tensor(per), torch.tensor(msk)
    pc = ds.physchem(seqs)
    pc = (pc - pc.mean(0)) / (pc.std(0) + 1e-8)
    pc_t = torch.tensor(pc.astype(np.float32))
    yt = torch.tensor(y)
    groups = B["clusters_train"][("greedy", 0.7)]

    print(f"\n{'='*112}\n{layer}\n{'='*112}", flush=True)
    for part in PARTITIONS:
        folds = B["folds"][part]
        fold_scores = {}
        for name, kw in ABLATIONS.items():
            t0 = time.time()
            use_plm = kw.get("use_plm", True)
            T = [per_t, msk_t, pc_t] if use_plm else [tok, msk_t, pc_t]
            mk = (lambda kw=kw: M.Proposed(EDIM, n_phys=pc.shape[1], **kw))
            fm, per_fold = [], []
            for tr, te in folds:
                tr, te = np.array(tr), np.array(te)
                gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
                a, b = next(gss.split(tr, y[tr], groups=groups[tr]))
                tr_i, va_i = tr[a], tr[b]
                if len(set(y[va_i].tolist())) < 2:
                    tr_i, va_i = tr[:int(.85 * len(tr))], tr[int(.85 * len(tr)):]
                pw = max((y[tr_i] == 0).sum() / max((y[tr_i] == 1).sum(), 1), 1e-3)
                p, yy, _, _, _ = M.train_eval(
                    mk, batches(T, yt, tr_i, BATCH, True),
                    batches(T, yt, va_i, 128, False),
                    batches(T, yt, te, 128, False),
                    pw, DEV, epochs=50, patience=8, seed=SEED)
                m = S.all_metrics(yy, p)
                fm.append(m)
                per_fold.append(m["MCC"])
            fold_scores[name] = per_fold
            agg = {k: float(np.nanmean([r[k] for r in fm])) for k in fm[0]}
            sd = {k: float(np.nanstd([r[k] for r in fm])) for k in fm[0]}
            rows.append(dict(layer=layer, partition=part, ablation=name, **agg,
                             **{k + "_sd": v for k, v in sd.items()}))
            print(f"  [{part:10s}] {name:<24s} MCC {agg['MCC']:.3f}±{sd['MCC']:.3f}"
                  f"  AUC {agg['AUC']:.3f}  ({time.time()-t0:.0f}s)", flush=True)

        # paired significance of every removal against the full model
        base = fold_scores["Proposed (full)"]
        print(f"     paired tests vs full model ({part}):")
        pv, nm = [], []
        for name, sc in fold_scores.items():
            if name == "Proposed (full)":
                continue
            t = S.paired_fold_test(base, sc)
            pv.append(t["wilcoxon_p"] if np.isfinite(t["wilcoxon_p"]) else 1.0)
            nm.append((name, t))
        adj = S.holm_bonferroni(pv)
        for (name, t), q in zip(nm, adj):
            for r in rows:
                if r["layer"] == layer and r["partition"] == part and r["ablation"] == name:
                    r["delta_vs_full"] = t["delta"]
                    r["wilcoxon_p"] = t["wilcoxon_p"]
                    r["holm_q"] = float(q)
                    r["cohen_dz"] = t["cohen_dz"]
            print(f"        {name:<24s} dMCC {t['delta']:+.3f}  dz {t['cohen_dz']:+.2f}"
                  f"  p {t['wilcoxon_p']:.4f}  Holm q {q:.4f}", flush=True)

import pandas as pd
pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results/ablation.csv"), index=False)
print("\n[saved] results/ablation.csv")
