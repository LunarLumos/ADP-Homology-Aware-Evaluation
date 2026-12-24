"""Efficiency benchmark - the evidence behind the parsimony claim.

ADP-Fuse is a stacked ensemble: 14 descriptor families x 3 gradient-boosting
learners = 42 single-feature models for layer 1, each of which must be fitted and
must run at inference, feeding a meta-learner. The proposed ADP-Hybrid is one
classifier over one concatenated feature vector.

"Matches its accuracy with far less machinery" is only a contribution if the
machinery is actually measured, so this script measures it: number of fitted
models, feature dimensionality, training wall-clock, inference throughput, and
serialised model size.

TRAINING DATA ONLY for fitting; timings use the training set.
"""
import os, sys, json, pickle, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import descriptors as ds
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier)
from sklearn.decomposition import PCA
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

SEED = 0
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
ESM = pickle.load(open(os.path.join(ROOT, "artifacts/esm_esm2_t33_650M_UR50D.pkl"), "rb"))
OUT = os.path.join(ROOT, "results")


def size_of(obj):
    return len(pickle.dumps(obj)) / 1024 ** 2      # MiB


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


BASE = {"GBT": lambda: HistGradientBoostingClassifier(max_iter=120, learning_rate=0.1,
                                                      random_state=SEED),
        "XGBT": lambda: XGBClassifier(n_estimators=120, max_depth=5, learning_rate=0.1,
                                      subsample=0.9, colsample_bytree=0.8, n_jobs=-1,
                                      random_state=SEED, eval_metric="logloss", verbosity=0),
        "LGBT": lambda: LGBMClassifier(n_estimators=120, learning_rate=0.1, num_leaves=31,
                                       random_state=SEED, n_jobs=-1, verbose=-1)}

rows = []
for layer in ("layer1", "layer2"):
    B = BENCH[layer]
    seqs, y = B["train_seq"], B["y_train"]
    clf_names = ["GBT", "XGBT", "LGBT"] if layer == "layer1" else ["GBT"]

    print(f"\n{'='*104}\n{layer.upper()}   n={len(y)}\n{'='*104}", flush=True)

    # ---------- ADP-Fuse-style stacked ensemble ----------
    t0 = time.time()
    blocks, _ = ds.adpfuse_blocks(seqs) if hasattr(ds, "adpfuse_blocks") else (None, None)
    if blocks is None:
        k3, _ = ds.kmer(seqs, 3, top=400)
        blocks = {"AAC": ds.aac(seqs), "DPC": ds.dpc(seqs), "TPC": k3, "DDE": ds.dde(seqs),
                  "CTD": ds.ctd(seqs), "XPAAC": ds.pseaac(seqs), "QSO": ds.qso(seqs),
                  "KSC": ds.ksc(seqs), "CKSAAGP": ds.cksaagp(seqs),
                  "GXPC": np.hstack([ds.gaac(seqs), ds.gdpc(seqs)]),
                  "ABC": ds.physchem(seqs), "BE": ds.binary_enc(seqs),
                  "BLOS": ds.blosum_enc(seqs), "ZSC": ds.zscale_enc(seqs)}
    feat_time_stack = time.time() - t0
    total_dim_stack = sum(v.shape[1] for v in blocks.values())

    t0 = time.time()
    fitted, meta_cols = [], []
    for bn, X in blocks.items():
        for cn in clf_names:
            oof = np.zeros(len(y))
            for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
                oof[b] = BASE[cn]().fit(X[a], y[a]).predict_proba(X[b])[:, 1]
            m = BASE[cn]().fit(X, y)
            fitted.append(m)
            meta_cols += [oof, (oof >= .5).astype(float)]
    meta = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                          random_state=SEED, n_jobs=-1, verbose=-1) if layer == "layer1" \
        else HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=SEED)
    meta.fit(np.column_stack(meta_cols), y)
    train_stack = time.time() - t0

    t0 = time.time()
    for _ in range(3):
        cols = []
        for (bn, X), m in zip([(b, blocks[b]) for b in blocks for _ in clf_names], fitted):
            p = m.predict_proba(X)[:, 1]
            cols += [p, (p >= .5).astype(float)]
        meta.predict_proba(np.column_stack(cols))
    inf_stack = (time.time() - t0) / 3

    n_models_stack = len(fitted) + 1
    size_stack = sum(size_of(m) for m in fitted) + size_of(meta)
    print(f"  stacked ensemble (ADP-Fuse design)")
    print(f"    fitted models        {n_models_stack}")
    print(f"    descriptor dims      {total_dim_stack}")
    print(f"    feature time         {feat_time_stack:.1f}s")
    print(f"    training time        {train_stack:.1f}s")
    print(f"    inference ({len(y)} pep) {inf_stack:.2f}s  ->  {len(y)/inf_stack:,.0f} pep/s")
    print(f"    serialised size      {size_stack:.1f} MiB", flush=True)

    # ---------- ADP-Hybrid ----------
    best = None
    for f_ in ("artifacts/hybrid_best_random.json", "artifacts/hybrid_best.json"):
        p_ = os.path.join(ROOT, f_)
        if os.path.exists(p_):
            best = json.load(open(p_))
            src = f_
            break
    if best is None or layer not in best:
        print("  ADP-Hybrid config not available yet; rerun after tuning completes")
        continue
    cfg = best[layer]

    t0 = time.time()
    d, _ = ds.build(seqs)
    k3, _ = ds.kmer(seqs, 3, top=400)
    d["KMER3"] = k3
    parts = [d[b] for b in cfg["blocks"]]
    if cfg["use_esm"]:
        E = np.stack([ESM["mean"][s] for s in seqs]).astype(np.float32)
        if cfg["esm_pca"]:
            E = PCA(n_components=min(cfg["esm_pca"], E.shape[1]), random_state=SEED).fit_transform(E)
        parts.append(E)
    X = np.hstack(parts).astype(np.float32)
    feat_time_hy = time.time() - t0

    t0 = time.time()
    model = rebuild(cfg["params"]).fit(X, y)
    train_hy = time.time() - t0
    t0 = time.time()
    for _ in range(3):
        model.predict_proba(X)
    inf_hy = (time.time() - t0) / 3
    size_hy = size_of(model)

    print(f"\n  ADP-Hybrid ({cfg['params']['model']}, from {src})")
    print(f"    fitted models        1")
    print(f"    feature dims         {X.shape[1]}")
    print(f"    feature time         {feat_time_hy:.1f}s"
          + ("  (excludes one-off ESM-2 embedding)" if cfg["use_esm"] else ""))
    print(f"    training time        {train_hy:.1f}s")
    print(f"    inference ({len(y)} pep) {inf_hy:.2f}s  ->  {len(y)/inf_hy:,.0f} pep/s")
    print(f"    serialised size      {size_hy:.1f} MiB")
    print(f"\n  ratios (stacked / hybrid): models {n_models_stack:.0f}x  "
          f"train {train_stack/max(train_hy,1e-9):.1f}x  "
          f"inference {inf_stack/max(inf_hy,1e-9):.1f}x  "
          f"size {size_stack/max(size_hy,1e-9):.1f}x", flush=True)

    rows.append(dict(layer=layer,
                     stack_models=n_models_stack, stack_dims=total_dim_stack,
                     stack_feat_s=feat_time_stack, stack_train_s=train_stack,
                     stack_infer_s=inf_stack, stack_size_mib=size_stack,
                     hybrid_models=1, hybrid_dims=int(X.shape[1]),
                     hybrid_feat_s=feat_time_hy, hybrid_train_s=train_hy,
                     hybrid_infer_s=inf_hy, hybrid_size_mib=size_hy,
                     hybrid_uses_esm=bool(cfg["use_esm"])))

import pandas as pd
if rows:
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "efficiency_benchmark.csv"), index=False)
    print(f"\n[saved] results/efficiency_benchmark.csv")
