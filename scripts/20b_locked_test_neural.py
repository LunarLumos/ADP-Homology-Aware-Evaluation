"""Locked evaluation, stage B - the proposed neural model on the independent test set.

Imports torch and NOTHING from LightGBM/XGBoost, for the libomp reason documented
in stage A. Five seeds are trained and averaged; the seed count and every
hyperparameter come from artifacts/locked_config.json, fixed before this ran.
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

SEED = 0
N_SEEDS = 5
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
ESM = pickle.load(open(os.path.join(ROOT, "artifacts/esm_esm2_t33_650M_UR50D.pkl"), "rb"))
EDIM = ESM["dim"]
LOCK = json.load(open(os.path.join(ROOT, "artifacts/locked_config.json")))


def tensors(seqs):
    n = len(seqs)
    per = np.zeros((n, M.MAXLEN, EDIM), dtype=np.float32)
    msk = np.ones((n, M.MAXLEN), dtype=bool)
    for i, s in enumerate(seqs):
        r = ESM["per_res"][s].astype(np.float32)
        L = min(len(s), M.MAXLEN)
        per[i, :L] = r[:L]
        msk[i, :L] = False
    return torch.tensor(per), torch.tensor(msk)


def batches(T, y, idx, bs, shuffle=False):
    idx = np.array(idx)
    if shuffle:
        idx = np.random.permutation(idx)
    return [[t[idx[i:i + bs]] for t in T] + [y[idx[i:i + bs]]]
            for i in range(0, len(idx), bs)]


OUTP = {}
for layer in ("layer1", "layer2"):
    B = BENCH[layer]
    tr_seq, y_tr = B["train_seq"], B["y_train"]
    te_seq, y_te = B["ind_seq"], B["y_ind"]
    groups = B["clusters_train"][("greedy", 0.7)]
    cfg = LOCK[layer].get("proposed_kwargs", {})
    trn = LOCK[layer].get("proposed_train", {})
    LR_, WD_, BS_ = trn.get("lr", 1e-3), trn.get("wd", 1e-2), trn.get("batch", 64)
    print(f"\n{'='*100}\n{layer.upper()} stage B  device={DEV}  {N_SEEDS} seeds\n"
          f"  config: {json.dumps(cfg)}\n  train: lr={LR_:.2e} wd={WD_:.2e} batch={BS_}\n{'='*100}",
          flush=True)

    per_tr, msk_tr = tensors(tr_seq)
    per_te, msk_te = tensors(te_seq)
    pc_tr = ds.physchem(tr_seq)
    mu, sg = pc_tr.mean(0), pc_tr.std(0) + 1e-8
    pc_te = torch.tensor(((ds.physchem(te_seq) - mu) / sg).astype(np.float32))
    pc_tr_t = torch.tensor(((pc_tr - mu) / sg).astype(np.float32))

    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
    a, b = next(gss.split(np.arange(len(y_tr)), y_tr, groups=groups))
    pw = (y_tr[a] == 0).sum() / max((y_tr[a] == 1).sum(), 1)
    Ttr = [per_tr, msk_tr, pc_tr_t]
    Tte = [per_te, msk_te, pc_te]
    ytr_t, yte_t = torch.tensor(y_tr), torch.tensor(y_te)

    seed_preds = []
    for sd in range(N_SEEDS):
        t0 = time.time()
        p, _, _, model, info = M.train_eval(
            lambda: M.Proposed(EDIM, n_phys=pc_tr.shape[1], **cfg),
            batches(Ttr, ytr_t, a, BS_, True),
            batches(Ttr, ytr_t, b, 128),
            batches(Tte, yte_t, np.arange(len(y_te)), 128),
            pw, DEV, epochs=50, lr=LR_, wd=WD_, patience=8, seed=sd)
        seed_preds.append(p)
        print(f"  seed {sd}: val AUC {info['val_score']:.3f}  "
              f"diverged steps {info['diverged_steps']}  ({time.time()-t0:.0f}s)", flush=True)
        if sd == 0:
            torch.save(model.state_dict(), os.path.join(ROOT, f"artifacts/final_{layer}.pt"))
    sp = np.array(seed_preds)
    np.save(os.path.join(ROOT, f"artifacts/seedpreds_{layer}.npy"), sp)
    OUTP[layer] = {"Proposed (this work)": sp.mean(0)}

pickle.dump(OUTP, open(os.path.join(ROOT, "artifacts/test_preds_neural.pkl"), "wb"))
print("\n[saved] artifacts/test_preds_neural.pkl")
