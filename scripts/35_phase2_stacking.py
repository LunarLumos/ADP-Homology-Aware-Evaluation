"""Phase 2 - stacking with deliberately diverse base learners, plus calibration.

Base learners, chosen to be diverse rather than redundant copies of one family:
  (a) the best classical model from the Phase 1 search
  (b) a length-only random forest (the confound baseline)
  (c) a homology-lookup score (no features, no learning)

All three are evaluated strictly out-of-fold on the homology-aware folds. The
meta-learner is fitted on out-of-fold base predictions only, so no base model
ever sees its own fold's held-out rows.

Calibration (isotonic and Platt/sigmoid) is tested on BOTH layers; the earlier
ensemble experiment only tried it on layer 2.

Reported against the single best model on identical folds, gain or loss.

TRAINING DATA ONLY.
"""
import os, sys, json, pickle, itertools, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import descriptors as ds
from sklearn.base import clone
from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

SEED = 0
PRIMARY = "greedy0.7"
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
P1 = json.load(open(os.path.join(ROOT, "artifacts/phase1_best.json")))
SHP = json.load(open(os.path.join(ROOT, "artifacts/shap_interactions.json")))
CANDIDATES = {"layer1": ["DPC", "KMER3", "PseAAC", "PhysChem"],
              "layer2": ["AAC", "CTD", "PseAAC", "LENGTH"]}


def build_blocks(seqs, wanted):
    out = {}
    for b in wanted:
        if b == "AAC":
            out[b] = (ds.aac(seqs), [f"AAC_{a}" for a in ds.AA])
        elif b == "DPC":
            out[b] = (ds.dpc(seqs), [f"DPC_{a}{c}" for a in ds.AA for c in ds.AA])
        elif b == "KMER3":
            m, v = ds.kmer(seqs, 3, top=400); out[b] = (m, [f"K3_{w}" for w in v])
        elif b == "CTD":
            m = ds.ctd(seqs); out[b] = (m, [f"CTD_{i}" for i in range(m.shape[1])])
        elif b == "PseAAC":
            m = ds.pseaac(seqs); out[b] = (m, [f"Pse_{i}" for i in range(m.shape[1])])
        elif b == "PhysChem":
            out[b] = (ds.physchem(seqs), [f"PC_{n}" for n in ds.PHYSCHEM_NAMES])
        elif b == "LENGTH":
            out[b] = (ds.length(seqs), ["LENGTH"])
        elif b == "BIOPHYS":
            out[b] = (ds.biophys(seqs), [f"BIO_{n}" for n in ds.BIOPHYS_NAMES])
    return out


def rebuild(p, pw):
    fam = p["model"]
    w = pw if p.get("balanced") else 1.0
    if fam == "LGBM":
        return LGBMClassifier(n_estimators=p["lgb_n"], num_leaves=p["lgb_leaves"],
                              learning_rate=p["lgb_lr"], feature_fraction=p["lgb_ff"],
                              bagging_fraction=p["lgb_bf"], bagging_freq=1,
                              min_child_samples=p["lgb_mcs"], reg_lambda=p["lgb_l2"],
                              scale_pos_weight=w, n_jobs=-1, random_state=SEED, verbose=-1)
    if fam == "XGB":
        return XGBClassifier(n_estimators=p["xgb_n"], max_depth=p["xgb_depth"],
                             learning_rate=p["xgb_lr"], subsample=p["xgb_sub"],
                             colsample_bytree=p["xgb_col"], min_child_weight=p["xgb_mcw"],
                             reg_lambda=p["xgb_l2"], gamma=p.get("xgb_gamma", 0.0),
                             scale_pos_weight=w, n_jobs=-1, random_state=SEED,
                             eval_metric="logloss", verbosity=0)
    if fam == "HistGB":
        return HistGradientBoostingClassifier(
            max_iter=p["hgb_n"], learning_rate=p["hgb_lr"],
            max_leaf_nodes=p["hgb_leaves"], min_samples_leaf=p.get("hgb_msl", 20),
            l2_regularization=p["hgb_l2"],
            class_weight="balanced" if p.get("balanced") else None, random_state=SEED)
    return CatBoostClassifier(iterations=p["cat_n"], depth=p["cat_depth"],
                              learning_rate=p["cat_lr"], l2_leaf_reg=p["cat_l2"],
                              scale_pos_weight=w, random_seed=SEED, verbose=0,
                              thread_count=-1, allow_writing_files=False)


rows = []
out = {}
for layer in ("layer1", "layer2"):
    B = BENCH[layer]
    seqs, y = B["train_seq"], B["y_train"]
    folds = B["folds"][PRIMARY]
    M = B["M_train"]
    pw = float((y == 0).sum() / max((y == 1).sum(), 1))
    cfg = P1[layer]
    cand = CANDIDATES[layer] + ["BIOPHYS"]
    blk = build_blocks(seqs, cand)
    names_all = sum([blk[b][1] for b in cand], [])
    full = np.hstack([blk[b][0] for b in cand]).astype(np.float32)
    n2c = {n: i for i, n in enumerate(names_all)}
    top = [n for n in SHP[layer]["top_names"] if n in n2c]
    inter, _ = [], None
    for a, b in itertools.combinations(top, 2):
        ca, cb = full[:, n2c[a]], full[:, n2c[b]]
        inter += [ca * cb, ca / (np.abs(cb) + 1e-6)]
    INTER = np.column_stack(inter).astype(np.float32) if inter else np.zeros((len(y), 0), np.float32)

    parts = [blk[b][0] for b in cfg["blocks"]]
    if cfg["use_interact"] and INTER.shape[1]:
        parts.append(INTER)
    X = np.hstack(parts).astype(np.float32)
    L = ds.length(seqs)

    print(f"\n{'='*104}\n{layer}: stacking on {len(folds)} {PRIMARY} folds   "
          f"base model = {cfg['params']['model']} on {X.shape[1]}D\n{'='*104}", flush=True)

    # ---- out-of-fold predictions for each base learner ----
    oof = {k: np.zeros(len(y)) for k in ("best", "length", "homology")}
    base = rebuild(cfg["params"], pw)
    for tr, te in folds:
        tr, te = np.array(tr), np.array(te)
        oof["best"][te] = clone(base).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        rf = RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1)
        oof["length"][te] = rf.fit(L[tr], y[tr]).predict_proba(L[te])[:, 1]
        sub = M[np.ix_(te, tr)]
        ytr = y[tr]
        p_ = sub[:, ytr == 1].max(axis=1) if (ytr == 1).any() else np.zeros(len(te))
        n_ = sub[:, ytr == 0].max(axis=1) if (ytr == 0).any() else np.zeros(len(te))
        oof["homology"][te] = (p_ - n_ + 1) / 2

    for k, v in oof.items():
        m = matthews_corrcoef(y, (v >= .5).astype(int))
        print(f"    base {k:10s} oof MCC {m:.4f}   AUC {roc_auc_score(y, v):.4f}")
        rows.append(dict(layer=layer, model=f"base:{k}", MCC=m, AUC=roc_auc_score(y, v)))

    single = matthews_corrcoef(y, (oof["best"] >= .5).astype(int))

    # ---- stacking: meta-learner on out-of-fold base predictions, itself cross-validated
    combos = [("best+length", ["best", "length"]),
              ("best+homology", ["best", "homology"]),
              ("best+length+homology", ["best", "length", "homology"])]
    best_cfg = (None, single)
    for tag, keys in combos:
        Z = np.column_stack([oof[k] for k in keys])
        meta_oof = np.zeros(len(y))
        for tr, te in folds:
            tr, te = np.array(tr), np.array(te)
            lr = LogisticRegression(max_iter=3000, random_state=SEED).fit(Z[tr], y[tr])
            meta_oof[te] = lr.predict_proba(Z[te])[:, 1]
        m = matthews_corrcoef(y, (meta_oof >= .5).astype(int))
        a = roc_auc_score(y, meta_oof)
        print(f"    stack {tag:24s} oof MCC {m:.4f} ({m-single:+.4f})  AUC {a:.4f}")
        rows.append(dict(layer=layer, model=f"stack:{tag}", MCC=m, AUC=a, gain=m - single))
        if m > best_cfg[1]:
            best_cfg = (("stack", tag, keys), m)

    # ---- calibration of the single best model, both methods, both layers
    for cal in ("isotonic", "sigmoid"):
        cal_oof = np.zeros(len(y))
        for tr, te in folds:
            tr, te = np.array(tr), np.array(te)
            if cal == "isotonic":
                f = IsotonicRegression(out_of_bounds="clip").fit(oof["best"][tr], y[tr])
                cal_oof[te] = f.predict(oof["best"][te])
            else:
                f = LogisticRegression(max_iter=3000, random_state=SEED).fit(
                    oof["best"][tr].reshape(-1, 1), y[tr])
                cal_oof[te] = f.predict_proba(oof["best"][te].reshape(-1, 1))[:, 1]
        m = matthews_corrcoef(y, (cal_oof >= .5).astype(int))
        a = roc_auc_score(y, cal_oof)
        print(f"    calib {cal:24s} oof MCC {m:.4f} ({m-single:+.4f})  AUC {a:.4f}")
        rows.append(dict(layer=layer, model=f"calib:{cal}", MCC=m, AUC=a, gain=m - single))
        if m > best_cfg[1]:
            best_cfg = (("calib", cal, None), m)

    verdict = ("no configuration beat the single model"
               if best_cfg[0] is None else f"{best_cfg[0][0]}:{best_cfg[0][1]}")
    print(f"    -> single best {single:.4f}; best combination {best_cfg[1]:.4f} "
          f"({best_cfg[1]-single:+.4f})  [{verdict}]")
    out[layer] = dict(single_oof=float(single), best_oof=float(best_cfg[1]),
                      gain=float(best_cfg[1] - single),
                      choice=None if best_cfg[0] is None else list(best_cfg[0][:2]))

pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results/phase2_stacking.csv"), index=False)
json.dump(out, open(os.path.join(ROOT, "artifacts/phase2_stacking.json"), "w"), indent=2)
print(f"\n[saved] results/phase2_stacking.csv and artifacts/phase2_stacking.json")
