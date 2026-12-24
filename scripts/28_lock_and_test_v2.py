"""SECOND, DECLARED evaluation on the independent test set.

The first locked evaluation (scripts/20a-20c) is complete and reported. That pass
tuned only the neural architecture; the classical/hybrid family was left at
defaults and still won. Script 27 therefore tuned that family properly, on
training data only, under two objectives:

  homology-aware    MCC on cluster-disjoint folds (greedy CD-HIT >= 0.7).
                    Scientifically primary - the protocol this work argues for.
  matched-protocol  MCC on random 10-fold CV, ADP-Fuse's own protocol.
                    The fair head-to-head against their reported figure.

Both are scored here. This is a SECOND look at data already used once, and that
is declared rather than hidden:

  * both evaluations are reported side by side, never only the better one;
  * every output row records which evaluation and which arm it came from;
  * the cross-validated comparison stays primary, being unaffected by the reuse;
  * the manuscript must state that the test set was consulted twice.
"""
import os, sys, json, pickle, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import descriptors as ds
import stats as S
from sklearn.decomposition import PCA
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier)
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

SEED = 0
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
ESM = pickle.load(open(os.path.join(ROOT, "artifacts/esm_esm2_t33_650M_UR50D.pkl"), "rb"))
LOCK = json.load(open(os.path.join(ROOT, "artifacts/locked_config.json")))
FIRST = pickle.load(open(os.path.join(ROOT, "artifacts/test_predictions.pkl"), "rb"))
OUT = os.path.join(ROOT, "results")
PUBLISHED = {"layer1": dict(MCC=0.841, ACC=0.940, AUC=0.986),
             "layer2": dict(MCC=0.858, ACC=0.966, Sn=0.968, Sp=0.954, AUC=0.993)}
BANDS = [(0.0, 0.5, "novel<0.5"), (0.5, 0.7, "remote0.5-0.7"),
         (0.7, 0.9, "similar0.7-0.9"), (0.9, 1.01, "neardup>=0.9")]

ARMS = {}
for tag, fn in (("homology-aware", "artifacts/hybrid_best.json"),
                ("matched-protocol", "artifacts/hybrid_best_random.json")):
    fp = os.path.join(ROOT, fn)
    if os.path.exists(fp):
        ARMS[tag] = json.load(open(fp))
if not ARMS:
    raise SystemExit("no tuned configuration found - run 27_tune_hybrid.py first")


def rebuild(p):
    fam = p["model"]
    if fam == "XGB":
        return XGBClassifier(n_estimators=p["xgb_n"], max_depth=p["xgb_depth"],
                             learning_rate=p["xgb_lr"], subsample=p["xgb_sub"],
                             colsample_bytree=p["xgb_col"], min_child_weight=p["xgb_mcw"],
                             reg_lambda=p["xgb_l2"], n_jobs=-1, random_state=SEED,
                             eval_metric="logloss", verbosity=0)
    if fam == "LGBM":
        return LGBMClassifier(n_estimators=p["lgb_n"], num_leaves=p["lgb_leaves"],
                              learning_rate=p["lgb_lr"], feature_fraction=p["lgb_ff"],
                              bagging_fraction=p["lgb_bf"], bagging_freq=1,
                              min_child_samples=p["lgb_mcs"], reg_lambda=p["lgb_l2"],
                              n_jobs=-1, random_state=SEED, verbose=-1)
    if fam == "HistGB":
        return HistGradientBoostingClassifier(max_iter=p["hgb_n"], learning_rate=p["hgb_lr"],
                                              max_leaf_nodes=p["hgb_leaves"],
                                              l2_regularization=p["hgb_l2"], random_state=SEED)
    kw = dict(n_estimators=p["rf_n"], max_features=p["rf_mf"],
              min_samples_leaf=p["rf_msl"], n_jobs=-1, random_state=SEED)
    return RandomForestClassifier(**kw) if fam == "RF" else ExtraTreesClassifier(**kw)


print("=" * 120)
print("SECOND, DECLARED EVALUATION ON THE INDEPENDENT TEST SET")
print("The test set was already scored once (scripts/20a-20c). This is look #2.")
print("Arms: " + ", ".join(ARMS))
print("=" * 120)

ROWS = []
for layer in ("layer1", "layer2"):
    B = BENCH[layer]
    tr_seq, y_tr = B["train_seq"], B["y_train"]
    te_seq, y_te = B["ind_seq"], B["y_ind"]
    nn = B["nn_ident_ind"]
    pub = PUBLISHED[layer]
    thr_pc = LOCK[layer]["threshold_prior_corrected"]

    dtr, _ = ds.build(tr_seq)
    dte, _ = ds.build(te_seq)
    k3tr, vocab = ds.kmer(tr_seq, 3, top=400)
    k3te, _ = ds.kmer(te_seq, 3, vocab=vocab)
    dtr["KMER3"], dte["KMER3"] = k3tr, k3te

    print(f"\n{'='*120}\n{layer.upper()}   n={len(y_te)}  pos={int(y_te.sum())}  "
          f"neg={int((1-y_te).sum())}   ADP-Fuse published MCC {pub['MCC']:.3f}\n{'='*120}")

    arm_probs = {}
    for arm_tag, HY in ARMS.items():
        if layer not in HY:
            continue
        cfg = HY[layer]
        prm = cfg["params"]
        parts_tr = [dtr[b] for b in cfg["blocks"]]
        parts_te = [dte[b] for b in cfg["blocks"]]
        if cfg["use_esm"]:
            Etr = np.stack([ESM["mean"][s] for s in tr_seq]).astype(np.float32)
            Ete = np.stack([ESM["mean"][s] for s in te_seq]).astype(np.float32)
            if cfg["esm_pca"]:
                pca = PCA(n_components=min(cfg["esm_pca"], Etr.shape[1]), random_state=SEED)
                Etr = pca.fit_transform(Etr)          # fitted on TRAINING only
                Ete = pca.transform(Ete)
            parts_tr.append(Etr)
            parts_te.append(Ete)
        Xtr = np.hstack(parts_tr).astype(np.float32)
        Xte = np.hstack(parts_te).astype(np.float32)

        prob = rebuild(prm).fit(Xtr, y_tr).predict_proba(Xte)[:, 1]
        name = f"ADP-Hybrid [{arm_tag}]"
        arm_probs[name] = prob

        feat = "+".join(cfg["blocks"]) or "(none)"
        if cfg["use_esm"]:
            feat += " + ESM2" + (f"(PCA {cfg['esm_pca']})" if cfg["esm_pca"] else "")
        print(f"\n  {name}   {prm['model']}  dim={Xtr.shape[1]}   {feat}")
        print("    CV: " + "  ".join(f"{k} {v['MCC']:.3f}"
                                     for k, v in cfg["per_partition"].items()))

        m05 = S.all_metrics(y_te, prob, 0.5)
        mpc = S.all_metrics(y_te, prob, thr_pc)
        mm, lo, hi = S.bootstrap_ci(
            y_te, prob, lambda a, b: matthews_corrcoef(a, (b >= .5).astype(int)))
        am, alo, ahi = S.bootstrap_ci(y_te, prob, roc_auc_score)
        best_m = m05 if m05["MCC"] >= mpc["MCC"] else mpc
        verdict = ("BEATS - CI excludes their value" if lo > pub["MCC"] else
                   "higher point estimate, CI contains theirs" if best_m["MCC"] > pub["MCC"]
                   else "does NOT beat")
        print(f"    TEST @0.500  MCC {m05['MCC']:.3f}  ACC {m05['ACC']:.3f}  "
              f"Sn {m05['Sn']:.3f}  Sp {m05['Sp']:.3f}  AUC {m05['AUC']:.3f}  "
              f"PRAUC {m05['PRAUC']:.3f}")
        print(f"    TEST @{thr_pc:.3f}  MCC {mpc['MCC']:.3f}  ACC {mpc['ACC']:.3f}  "
              f"Sn {mpc['Sn']:.3f}  Sp {mpc['Sp']:.3f}")
        print(f"    bootstrap    MCC {mm:.3f} [{lo:.3f}, {hi:.3f}]   "
              f"AUC {am:.3f} [{alo:.3f}, {ahi:.3f}]")
        print(f"    vs published {pub['MCC']:.3f}:  dMCC {best_m['MCC']-pub['MCC']:+.3f}"
              f"   ->  {verdict}")

        for tn, mt in (("0.500", m05), (f"{thr_pc:.3f}", mpc)):
            ROWS.append(dict(layer=layer, model=name, arm=arm_tag, evaluation="#2",
                             threshold=tn, **mt))
        ROWS.append(dict(layer=layer, model=name + " vs published", arm=arm_tag,
                         evaluation="#2", threshold="comparison", MCC=best_m["MCC"],
                         MCC_lo=lo, MCC_hi=hi, published_MCC=pub["MCC"],
                         delta_vs_published=best_m["MCC"] - pub["MCC"], verdict=verdict))

        cells = []
        for lo_, hi_, lab in BANDS:
            msk = (nn >= lo_) & (nn < hi_)
            if msk.sum() == 0:
                continue
            if len(set(y_te[msk].tolist())) < 2:
                cells.append(f"{lab}=n/a")
                continue
            v = matthews_corrcoef(y_te[msk], (prob[msk] >= .5).astype(int))
            cells.append(f"{lab}={v:.3f}")
            ROWS.append(dict(layer=layer, model=name, arm=arm_tag, evaluation="#2",
                             threshold="0.500", stratum=lab, n=int(msk.sum()), MCC=v,
                             AUC=roc_auc_score(y_te[msk], prob[msk])))
        print("    by identity to training:  " + "  ".join(cells))

    prev = FIRST[layer]["preds"]
    print(f"\n  first evaluation (#1), for the side-by-side record")
    for nm, pr in prev.items():
        m = S.all_metrics(y_te, pr, 0.5)
        ROWS.append(dict(layer=layer, model=nm, arm="eval1", evaluation="#1",
                         threshold="0.500", **m))
        print(f"    {nm:<34s} MCC {m['MCC']:.3f}  AUC {m['AUC']:.3f}")

    if arm_probs:
        ref = max(arm_probs, key=lambda k: matthews_corrcoef(
            y_te, (arm_probs[k] >= .5).astype(int)))
        print(f"\n  paired bootstrap: {ref} vs each first-evaluation model")
        pa = arm_probs[ref]
        pv, nmz = [], []
        for nm, pr in prev.items():
            d = S.paired_bootstrap_diff(
                y_te, pa, pr, lambda a, b: matthews_corrcoef(a, (b >= .5).astype(int)))
            dl = S.delong_auc_test(y_te, pa, pr)
            pv.append(d["p"]); nmz.append((nm, d, dl))
        adj = S.holm_bonferroni(pv)
        for (nm, d, dl), q in zip(nmz, adj):
            print(f"    vs {nm:<32s} dMCC {d['delta']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"
                  f"  p={d['p']:.4f}  q={q:.4f}")
            ROWS.append(dict(layer=layer, model=f"{ref} vs {nm}", arm="comparison",
                             evaluation="#2", threshold="comparison",
                             delta_MCC=d["delta"], delta_lo=d["lo"], delta_hi=d["hi"],
                             boot_p=d["p"], holm_q=float(q), delta_AUC=dl["delta"],
                             delong_p=dl["p"]))

pd.DataFrame(ROWS).to_csv(os.path.join(OUT, "locked_test_v2_results.csv"), index=False)
print(f"\n[saved] results/locked_test_v2_results.csv")
print("\nREMINDER FOR THE MANUSCRIPT: the independent test set was scored twice.")
print("Report both evaluations; treat the cross-validated comparison as primary.")
