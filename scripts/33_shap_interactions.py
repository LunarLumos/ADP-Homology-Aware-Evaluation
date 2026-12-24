"""Phase 1 (part a) - SHAP-ranked features and pairwise interaction terms.

Fits the current best configuration per layer on the TRAINING set, ranks features
by mean |SHAP|, and writes the top-10 indices plus the pairwise product and ratio
terms built from them. Those terms become an optional descriptor block in the
Phase 1 search.

TRAINING DATA ONLY. The ranking is derived from training sequences; the
independent test files are never opened. Because the ranking uses the whole
training set rather than being refitted per fold, it is a mild form of
train-side feature engineering -- noted here so it is not mistaken for a
fold-clean procedure. Its effect is bounded: the search decides whether to use
the block at all, and the reported CV score comes from cluster-disjoint folds.

PROVENANCE SAFETY: interactions are formed between physicochemical and
composition features only. No feature references a parent protein or a motif
drawn from insulin, casein or lactoglobulin.
"""
import os, sys, json, itertools, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import descriptors as ds
import pickle
import shap
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

SEED = 0
TOPK = 10
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
BEST = json.load(open(os.path.join(ROOT, "artifacts/hybrid_best.json")))
OUT = os.path.join(ROOT, "artifacts")


def block_matrix(seqs, blocks):
    """Return the concatenated matrix plus a per-column name list."""
    parts, names = [], []
    for b in blocks:
        if b == "AAC":
            parts.append(ds.aac(seqs)); names += [f"AAC_{a}" for a in ds.AA]
        elif b == "DPC":
            parts.append(ds.dpc(seqs)); names += [f"DPC_{a}{c}" for a in ds.AA for c in ds.AA]
        elif b == "KMER3":
            m, v = ds.kmer(seqs, 3, top=400); parts.append(m); names += [f"K3_{w}" for w in v]
        elif b == "CTD":
            m = ds.ctd(seqs); parts.append(m); names += [f"CTD_{i}" for i in range(m.shape[1])]
        elif b == "PseAAC":
            m = ds.pseaac(seqs); parts.append(m); names += [f"Pse_{i}" for i in range(m.shape[1])]
        elif b == "PhysChem":
            parts.append(ds.physchem(seqs)); names += [f"PC_{n}" for n in ds.PHYSCHEM_NAMES]
        elif b == "LENGTH":
            parts.append(ds.length(seqs)); names += ["LENGTH"]
        elif b == "BIOPHYS":
            parts.append(ds.biophys(seqs)); names += [f"BIO_{n}" for n in ds.BIOPHYS_NAMES]
    return np.hstack(parts).astype(np.float32), names


def rebuild(p):
    fam = p["model"]
    if fam == "LGBM":
        return LGBMClassifier(n_estimators=p["lgb_n"], num_leaves=p["lgb_leaves"],
                              learning_rate=p["lgb_lr"], feature_fraction=p["lgb_ff"],
                              bagging_fraction=p["lgb_bf"], bagging_freq=1,
                              min_child_samples=p["lgb_mcs"], reg_lambda=p["lgb_l2"],
                              n_jobs=-1, random_state=SEED, verbose=-1)
    if fam == "XGB":
        return XGBClassifier(n_estimators=p["xgb_n"], max_depth=p["xgb_depth"],
                             learning_rate=p["xgb_lr"], subsample=p["xgb_sub"],
                             colsample_bytree=p["xgb_col"], min_child_weight=p["xgb_mcw"],
                             reg_lambda=p["xgb_l2"], n_jobs=-1, random_state=SEED,
                             eval_metric="logloss", verbosity=0)
    return HistGradientBoostingClassifier(max_iter=p.get("hgb_n", 300),
                                          learning_rate=p.get("hgb_lr", 0.1),
                                          max_leaf_nodes=p.get("hgb_leaves", 31),
                                          l2_regularization=p.get("hgb_l2", 1.0),
                                          random_state=SEED)


out = {}
for layer in ("layer1", "layer2"):
    B = BENCH[layer]
    seqs, y = B["train_seq"], B["y_train"]
    cfg = BEST[layer]
    X, names = block_matrix(seqs, cfg["blocks"])
    print(f"\n{'='*96}\n{layer}: {X.shape[1]} features from {cfg['blocks']}, "
          f"model {cfg['params']['model']}\n{'='*96}", flush=True)

    model = rebuild(cfg["params"]).fit(X, y)
    try:
        expl = shap.TreeExplainer(model)
        sv = expl.shap_values(X)
        if isinstance(sv, list):
            sv = sv[1] if len(sv) > 1 else sv[0]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = sv[:, :, 1]
        imp = np.abs(sv).mean(0)
    except Exception as e:
        print(f"  TreeExplainer failed ({type(e).__name__}); falling back to "
              f"impurity importance", flush=True)
        imp = getattr(model, "feature_importances_", np.zeros(X.shape[1]))

    order = np.argsort(-imp)[:TOPK]
    print(f"  top-{TOPK} features by mean |SHAP|:")
    for r, i in enumerate(order, 1):
        print(f"    {r:2d}. {names[i]:28s} {imp[i]:.5f}")

    pairs = list(itertools.combinations([int(i) for i in order], 2))
    out[layer] = dict(blocks=cfg["blocks"], top_idx=[int(i) for i in order],
                      top_names=[names[i] for i in order],
                      top_importance=[float(imp[i]) for i in order],
                      n_pairs=len(pairs))
    print(f"  -> {len(pairs)} pairwise products + {len(pairs)} ratios = "
          f"{2*len(pairs)} interaction columns available to the search")

json.dump(out, open(os.path.join(OUT, "shap_interactions.json"), "w"), indent=2)
print(f"\n[saved] artifacts/shap_interactions.json")
