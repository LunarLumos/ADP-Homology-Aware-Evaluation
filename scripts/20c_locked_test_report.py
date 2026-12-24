"""Locked evaluation, stage C - metrics, confidence intervals and statistics.

Reads the prediction vectors written by stages A and B and does no model fitting
of its own, so it imports neither torch nor LightGBM. This is where the single
locked comparison against the mother paper is reported.
"""
import os, sys, json, pickle, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import stats as S
from sklearn.metrics import matthews_corrcoef, roc_auc_score

BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
LOCK = json.load(open(os.path.join(ROOT, "artifacts/locked_config.json")))
CLS = pickle.load(open(os.path.join(ROOT, "artifacts/test_preds_classical.pkl"), "rb"))
NEU_PATH = os.path.join(ROOT, "artifacts/test_preds_neural.pkl")
NEU = pickle.load(open(NEU_PATH, "rb")) if os.path.exists(NEU_PATH) else {}
OUT = os.path.join(ROOT, "results")

PUBLISHED = {"layer1": dict(MCC=0.841, ACC=0.940, AUC=0.986),
             "layer2": dict(MCC=0.858, ACC=0.966, Sn=0.968, Sp=0.954, AUC=0.993)}
BANDS = [(0.0, 0.5, "novel <0.5"), (0.5, 0.7, "remote 0.5-0.7"),
         (0.7, 0.9, "similar 0.7-0.9"), (0.9, 1.01, "near-dup >=0.9")]

ALL, PROBS = [], {}
for layer in ("layer1", "layer2"):
    D = CLS[layer]
    y, nn = D["y"], D["nn"]
    preds = dict(D["preds"])
    preds.update(NEU.get(layer, {}))
    PROBS[layer] = dict(preds=preds, y=y, nn=nn, seqs=D["seqs"], ids=D["ids"])
    thr_pc = LOCK[layer]["threshold_prior_corrected"]

    print(f"\n{'='*126}")
    print(f"{layer.upper()}  LOCKED INDEPENDENT-TEST EVALUATION   n={len(y)}  "
          f"pos={int(y.sum())}  neg={int((1-y).sum())}")
    print("=" * 126)

    for tname, thr in (("0.500 (default)", 0.5), (f"{thr_pc:.3f} (prior-corrected)", thr_pc)):
        print(f"\n  threshold = {tname}")
        print(f"    {'model':<32s} {'MCC':>7s} {'ACC':>7s} {'BACC':>7s} {'Sn':>7s} "
              f"{'Sp':>7s} {'F1':>7s} {'AUC':>7s} {'PRAUC':>7s}")
        for name, p in preds.items():
            m = S.all_metrics(y, p, thr)
            ALL.append(dict(layer=layer, model=name, threshold=tname, **m))
            print(f"    {name:<32s} {m['MCC']:7.3f} {m['ACC']:7.3f} {m['BACC']:7.3f} "
                  f"{m['Sn']:7.3f} {m['Sp']:7.3f} {m['F1']:7.3f} {m['AUC']:7.3f} {m['PRAUC']:7.3f}")
        if thr == 0.5:
            pb = PUBLISHED[layer]
            print(f"    {'ADP-Fuse (AS PUBLISHED)':<32s} {pb['MCC']:7.3f} {pb['ACC']:7.3f} "
                  f"{'':>7s} {pb.get('Sn', np.nan):7.3f} {pb.get('Sp', np.nan):7.3f} "
                  f"{'':>7s} {pb['AUC']:7.3f}")

    print(f"\n  bootstrap 95% CIs (2000 stratified resamples, threshold 0.5)")
    for name, p in preds.items():
        mm, lo, hi = S.bootstrap_ci(y, p, lambda a, b: matthews_corrcoef(a, (b >= .5).astype(int)))
        am, alo, ahi = S.bootstrap_ci(y, p, roc_auc_score)
        print(f"    {name:<32s} MCC {mm:.3f} [{lo:.3f}, {hi:.3f}]   AUC {am:.3f} [{alo:.3f}, {ahi:.3f}]")
        for r in ALL:
            if r["layer"] == layer and r["model"] == name and r["threshold"].startswith("0.500"):
                r.update(MCC_lo=lo, MCC_hi=hi, AUC_lo=alo, AUC_hi=ahi)

    print(f"\n  MCC stratified by each test peptide's identity to the training set")
    hdr = "    " + f"{'stratum':<17s}{'n':>5s}{'pos':>5s}  " + "".join(f"{k[:17]:>19s}" for k in preds)
    print(hdr)
    for lo_, hi_, nm in BANDS:
        msk = (nn >= lo_) & (nn < hi_)
        if msk.sum() == 0:
            continue
        cells = []
        for name, p in preds.items():
            if len(set(y[msk].tolist())) < 2:
                cells.append(f"{'n/a (1 class)':>19s}")
            else:
                v = matthews_corrcoef(y[msk], (p[msk] >= .5).astype(int))
                cells.append(f"{v:19.3f}")
                ALL.append(dict(layer=layer, model=name, threshold="0.500 (default)",
                                stratum=nm, n=int(msk.sum()), MCC=v,
                                AUC=roc_auc_score(y[msk], p[msk])))
        print(f"    {nm:<17s}{int(msk.sum()):5d}{int(y[msk].sum()):5d}  " + "".join(cells))

    ref = "Proposed (this work)" if "Proposed (this work)" in preds else "Selected classical (ALL_noLen)"
    print(f"\n  paired bootstrap, {ref} vs each comparator (MCC at 0.5, 2000 resamples)")
    pa = preds[ref]
    pv, names = [], []
    for name, pb_ in preds.items():
        if name == ref:
            continue
        d = S.paired_bootstrap_diff(y, pa, pb_,
                                    lambda a, b: matthews_corrcoef(a, (b >= .5).astype(int)))
        dl = S.delong_auc_test(y, pa, pb_)
        pv.append(d["p"]); names.append((name, d, dl))
    adj = S.holm_bonferroni(pv)
    for (name, d, dl), q in zip(names, adj):
        print(f"    vs {name:<32s} dMCC {d['delta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] "
              f"p={d['p']:.4f} q={q:.4f} | dAUC {dl['delta']:+.3f} DeLong p={dl['p']:.3g}")
        ALL.append(dict(layer=layer, model=f"{ref} vs {name}", threshold="comparison",
                        delta_MCC=d["delta"], delta_lo=d["lo"], delta_hi=d["hi"],
                        boot_p=d["p"], holm_q=float(q),
                        delta_AUC=dl["delta"], delong_p=dl["p"]))

    print(f"\n  vs the published figure (point estimate, no CI available for theirs)")
    pb = PUBLISHED[layer]
    for name, p in preds.items():
        m = S.all_metrics(y, p, 0.5)
        print(f"    {name:<32s} dMCC vs published {m['MCC'] - pb['MCC']:+.3f}   "
              f"dAUC {m['AUC'] - pb['AUC']:+.3f}")

pickle.dump(PROBS, open(os.path.join(ROOT, "artifacts/test_predictions.pkl"), "wb"))
pd.DataFrame(ALL).to_csv(os.path.join(OUT, "locked_test_results.csv"), index=False)
print(f"\n[saved] results/locked_test_results.csv  and  artifacts/test_predictions.pkl")

print(f"\n{'='*126}\nCOMPOSITE TWO-LAYER EVALUATION (peptides unseen by BOTH layers)\n{'='*126}")
l1, l2 = BENCH["layer1"], BENCH["layer2"]
l2_train = set(l2["train_seq"])
clean = [i for i, s in enumerate(l1["ind_seq"]) if l1["y_ind"][i] == 1 and s not in l2_train]
n_pos = int(l1["y_ind"].sum())
print(f"  layer-1 independent ADPs absent from layer-2 training: {len(clean)} of {n_pos}")
print(f"  the other {n_pos - len(clean)} ({100*(n_pos-len(clean))/n_pos:.1f}%) were memorised by")
print(f"  layer 2 during its own training, so the deployed cascade cannot be honestly")
print(f"  evaluated on them.")
json.dump(dict(clean_composite_n=len(clean), layer1_test_pos=n_pos,
               contaminated=n_pos - len(clean),
               clean_composite_ids=[l1["ind_ids"][i] for i in clean]),
          open(os.path.join(OUT, "composite_clean_set.json"), "w"), indent=2)
print(f"\n[saved] results/composite_clean_set.json")
