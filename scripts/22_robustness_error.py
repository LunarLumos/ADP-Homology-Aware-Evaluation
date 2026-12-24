"""Phases 19-20 - robustness sweeps and error analysis.

Runs AFTER the lock, on the locked test predictions and on training-set CV.
Reports where the model fails; failure cases are not suppressed.
"""
import os, sys, json, pickle, warnings, collections
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, AA
import descriptors as ds
import stats as S
from sklearn.metrics import matthews_corrcoef, roc_auc_score

BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
PROBS = pickle.load(open(os.path.join(ROOT, "artifacts/test_predictions.pkl"), "rb"))
OUT = os.path.join(ROOT, "results")
rows, err_rows = [], []

for layer in ("layer1", "layer2"):
    B = BENCH[layer]
    D = PROBS[layer]
    y, seqs, nn = D["y"], D["seqs"], D["nn"]
    p = D["preds"]["Proposed (this work)"]
    yh = (p >= 0.5).astype(int)
    L = np.array([len(s) for s in seqs])
    print(f"\n{'='*112}\n{layer.upper()}  robustness and error analysis\n{'='*112}")

    # ---------- seed robustness ----------
    sp = np.load(os.path.join(ROOT, f"artifacts/seedpreds_{layer}.npy"))
    mccs = [matthews_corrcoef(y, (sp[i] >= .5).astype(int)) for i in range(sp.shape[0])]
    aucs = [roc_auc_score(y, sp[i]) for i in range(sp.shape[0])]
    print(f"\n  seed robustness ({sp.shape[0]} seeds, each retrained end to end)")
    print(f"    MCC {np.mean(mccs):.3f} ± {np.std(mccs):.3f}   range [{min(mccs):.3f}, {max(mccs):.3f}]")
    print(f"    AUC {np.mean(aucs):.3f} ± {np.std(aucs):.3f}   range [{min(aucs):.3f}, {max(aucs):.3f}]")
    print(f"    ensemble of the {sp.shape[0]} seeds: MCC {matthews_corrcoef(y, yh):.3f}  "
          f"AUC {roc_auc_score(y, p):.3f}")
    rows.append(dict(layer=layer, axis="seed", stratum="all", n=len(y),
                     MCC=float(np.mean(mccs)), MCC_sd=float(np.std(mccs)),
                     AUC=float(np.mean(aucs)), AUC_sd=float(np.std(aucs))))

    # ---------- length strata ----------
    print(f"\n  by peptide length")
    qs = np.quantile(L, [0, .25, .5, .75, 1.0])
    print(f"    {'stratum':<16s} {'n':>5s} {'pos':>5s} {'MCC':>8s} {'AUC':>8s} {'Sn':>7s} {'Sp':>7s}")
    # Every quartile is reported, including those that cannot be scored, so that
    # the strata account for all n test peptides. A quartile holding a single
    # class has no defined MCC or AUC; skipping it silently would drop peptides
    # from the table without saying so.
    for i in range(4):
        lo, hi = qs[i], qs[i + 1]
        m = (L >= lo) & (L <= hi) if i == 3 else (L >= lo) & (L < hi)
        npos, nneg = int((y[m] == 1).sum()), int((y[m] == 0).sum())
        scoreable = m.sum() >= 5 and npos > 0 and nneg > 0
        sn = (yh[m][y[m] == 1] == 1).mean() if npos else np.nan
        sp_ = (yh[m][y[m] == 0] == 0).mean() if nneg else np.nan
        mcc = matthews_corrcoef(y[m], yh[m]) if scoreable else np.nan
        auc = roc_auc_score(y[m], p[m]) if scoreable else np.nan
        note = "" if scoreable else ("single class" if m.sum() >= 5 else "n < 5")
        print(f"    {f'{lo:.0f}-{hi:.0f} aa':<16s} {m.sum():5d} {npos:5d} "
              f"{mcc:8.3f} {auc:8.3f} {sn:7.3f} {sp_:7.3f}  {note}")
        rows.append(dict(layer=layer, axis="length", stratum=f"{lo:.0f}-{hi:.0f}",
                         n=int(m.sum()), n_pos=npos, n_neg=nneg,
                         MCC=mcc, AUC=auc, note=note))

    # ---------- homology strata ----------
    print(f"\n  by identity to the training set")
    print(f"    {'stratum':<16s} {'n':>5s} {'pos':>5s} {'MCC':>8s} {'AUC':>8s} {'Sn':>7s} {'Sp':>7s}")
    for lo, hi, nm in [(0, .5, "novel <0.5"), (.5, .7, "remote 0.5-0.7"),
                       (.7, .9, "similar 0.7-0.9"), (.9, 1.01, "near-dup >=0.9")]:
        m = (nn >= lo) & (nn < hi)
        if m.sum() < 3:
            continue
        two = len(set(y[m].tolist())) > 1
        sn = (yh[m][y[m] == 1] == 1).mean() if (y[m] == 1).any() else np.nan
        sp_ = (yh[m][y[m] == 0] == 0).mean() if (y[m] == 0).any() else np.nan
        print(f"    {nm:<16s} {m.sum():5d} {int(y[m].sum()):5d} "
              f"{matthews_corrcoef(y[m], yh[m]) if two else float('nan'):8.3f} "
              f"{roc_auc_score(y[m], p[m]) if two else float('nan'):8.3f} {sn:7.3f} {sp_:7.3f}")
        rows.append(dict(layer=layer, axis="homology", stratum=nm, n=int(m.sum()),
                         MCC=matthews_corrcoef(y[m], yh[m]) if two else np.nan,
                         AUC=roc_auc_score(y[m], p[m]) if two else np.nan,
                         Sn=float(sn) if np.isfinite(sn) else np.nan,
                         Sp=float(sp_) if np.isfinite(sp_) else np.nan))

    # ---------- class-prior / threshold sensitivity ----------
    print(f"\n  threshold sensitivity")
    print(f"    {'threshold':>10s} {'MCC':>8s} {'Sn':>7s} {'Sp':>7s} {'F1':>7s}")
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        m = S.all_metrics(y, p, t)
        print(f"    {t:10.2f} {m['MCC']:8.3f} {m['Sn']:7.3f} {m['Sp']:7.3f} {m['F1']:7.3f}")
        rows.append(dict(layer=layer, axis="threshold", stratum=str(t), n=len(y), **m))

    # ---------- error analysis ----------
    fp = np.where((yh == 1) & (y == 0))[0]
    fn = np.where((yh == 0) & (y == 1))[0]
    tp = np.where((yh == 1) & (y == 1))[0]
    tn = np.where((yh == 0) & (y == 0))[0]
    print(f"\n  error composition:  TP {len(tp)}  TN {len(tn)}  FP {len(fp)}  FN {len(fn)}")

    def prof(idx, name):
        if len(idx) == 0:
            print(f"    {name:<26s} none")
            return
        ss = [seqs[i] for i in idx]
        pcm = ds.physchem(ss).mean(0)
        print(f"    {name:<26s} n={len(idx):4d}  len {np.mean([len(s) for s in ss]):5.1f}"
              f"  nn-ident {nn[idx].mean():.3f}  gravy {pcm[2]:+.2f}"
              f"  charge {pcm[4]:+.2f}  Pro {100*pcm[15]:.1f}%  mean p {p[idx].mean():.3f}")

    prof(tp, "true positives"); prof(tn, "true negatives")
    prof(fp, "FALSE POSITIVES"); prof(fn, "FALSE NEGATIVES")

    for nm, idx in (("FP", fp), ("FN", fn)):
        for i in idx[:15]:
            err_rows.append(dict(layer=layer, kind=nm, id=D["ids"][i], seq=seqs[i],
                                 length=len(seqs[i]), nn_identity=float(nn[i]),
                                 p=float(p[i]), y=int(y[i])))

    if len(fn):
        print(f"\n  hardest false negatives (true ADPs the model missed)")
        for i in fn[np.argsort(p[fn])][:6]:
            print(f"    p={p[i]:.3f}  nn={nn[i]:.2f}  len={len(seqs[i]):2d}  {seqs[i]}")
    if len(fp):
        print(f"\n  most confident false positives")
        for i in fp[np.argsort(-p[fp])][:6]:
            print(f"    p={p[i]:.3f}  nn={nn[i]:.2f}  len={len(seqs[i]):2d}  {seqs[i]}")

pd.DataFrame(rows).to_csv(os.path.join(OUT, "robustness.csv"), index=False)
pd.DataFrame(err_rows).to_csv(os.path.join(OUT, "error_cases.csv"), index=False)
print(f"\n[saved] results/robustness.csv and results/error_cases.csv")
