"""ADP-Hybrid, final form: top-k ensemble + probability calibration.

Two accuracy levers the single-best-trial model leaves on the table:

  1. ENSEMBLE. Optuna evaluates 60 configurations and we keep one. Soft-voting
     the top-k diverse configurations typically recovers 0.01-0.02 MCC, because
     the runner-up configurations make partly decorrelated errors.
  2. CALIBRATION. Gradient-boosted probabilities are poorly calibrated, which
     costs MCC at a fixed 0.5 threshold. Isotonic calibration is fitted inside
     cross-validation, never on the test set.

k and the calibration choice are selected on cross-validated MCC, on TRAINING
DATA ONLY. The independent test files are not opened here.
"""
import os, sys, json, pickle, time, warnings
import numpy as np
import optuna
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import descriptors as ds
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier)
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

SEED = 0
OBJ = os.environ.get("HYBRID_OBJECTIVE", "random")
TOPK = [1, 3, 5, 8]
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
ESM = pickle.load(open(os.path.join(ROOT, "artifacts/esm_esm2_t33_650M_UR50D.pkl"), "rb"))
BLOCK_NAMES = ["AAC", "DPC", "KMER3", "CTD", "PseAAC", "PhysChem", "LENGTH"]
DB = "sqlite:///" + os.path.join(ROOT, f"artifacts/optuna_hybrid{'' if OBJ=='greedy0.7' else '_'+OBJ}.db")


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


def features(seqs, blocks_cache, params, esm_all):
    chosen = [b for b in BLOCK_NAMES if params.get(f"use_{b}", False)]
    parts = [blocks_cache[b] for b in chosen]
    npca = 0
    if params.get("use_ESM", False):
        npca = params.get("esm_pca", 0)
        parts.append(esm_all)
    if not parts:
        parts = [blocks_cache["AAC"]]
        chosen = ["AAC"]
    return np.hstack(parts).astype(np.float32), chosen, bool(params.get("use_ESM", False)), npca


out = {}
for layer in ("layer1", "layer2"):
    B = BENCH[layer]
    seqs, y = B["train_seq"], B["y_train"]
    blocks, _ = ds.build(seqs)
    esm_all = np.stack([ESM["mean"][s] for s in seqs]).astype(np.float32)
    folds = B["folds"][OBJ if OBJ != "random" else "random"]

    for nm in (f"hybrid_{layer}", f"hybrid_{OBJ}_{layer}"):
        try:
            study = optuna.load_study(study_name=nm, storage=DB)
            break
        except Exception:
            study = None
    if study is None:
        print(f"{layer}: no study found in {DB}")
        continue
    done = [t for t in study.trials if t.state.name == "COMPLETE"]
    done.sort(key=lambda t: -t.value)
    print(f"\n{'='*104}\n{layer.upper()}  objective={OBJ}  {len(done)} completed trials  "
          f"best single {done[0].value:.4f}\n{'='*104}", flush=True)

    # out-of-fold probabilities for each of the top configurations
    oof = {}
    for rank, t in enumerate(done[:max(TOPK)]):
        X, chosen, use_esm, npca = features(seqs, blocks, t.params, esm_all)
        n_esm = esm_all.shape[1]
        p_oof = np.zeros(len(y))
        for tr, te in folds:
            tr, te = np.array(tr), np.array(te)
            Xtr, Xte = X[tr], X[te]
            if npca:
                d = X.shape[1] - n_esm
                pca = PCA(n_components=min(npca, len(tr) - 1, n_esm), random_state=SEED)
                Xtr = np.hstack([Xtr[:, :d], pca.fit_transform(Xtr[:, d:])])
                Xte = np.hstack([Xte[:, :d], pca.transform(Xte[:, d:])])
            m = clone(rebuild(t.params)).fit(Xtr, y[tr])
            p_oof[te] = m.predict_proba(Xte)[:, 1]
        oof[rank] = p_oof
        print(f"   rank {rank+1}: cv MCC {t.value:.4f}  oof MCC "
              f"{matthews_corrcoef(y, (p_oof >= .5).astype(int)):.4f}  "
              f"{t.params['model']}  esm={use_esm}", flush=True)

    print(f"\n   soft-voting ensembles (out-of-fold, training only)")
    best = (None, -1)
    for k in TOPK:
        if k > len(oof):
            continue
        P = np.mean([oof[r] for r in range(k)], axis=0)
        mcc = matthews_corrcoef(y, (P >= .5).astype(int))
        auc = roc_auc_score(y, P)
        # isotonic calibration, fitted out-of-fold on the ensemble score
        from sklearn.isotonic import IsotonicRegression
        cal = np.zeros(len(y))
        for tr, te in folds:
            tr, te = np.array(tr), np.array(te)
            ir = IsotonicRegression(out_of_bounds="clip").fit(P[tr], y[tr])
            cal[te] = ir.predict(P[te])
        mcc_cal = matthews_corrcoef(y, (cal >= .5).astype(int))
        tag = ""
        if max(mcc, mcc_cal) > best[1]:
            best = ((k, mcc_cal > mcc), max(mcc, mcc_cal)); tag = "  <-- best"
        print(f"     top-{k}: MCC {mcc:.4f}  AUC {auc:.4f}   "
              f"calibrated MCC {mcc_cal:.4f}{tag}", flush=True)

    (k_best, use_cal), score = best
    single = matthews_corrcoef(y, (oof[0] >= .5).astype(int))
    print(f"\n   SELECTED: top-{k_best} ensemble"
          f"{' + isotonic calibration' if use_cal else ''}   "
          f"oof MCC {score:.4f}   (single best {single:.4f}, gain {score-single:+.4f})")

    out[layer] = dict(objective=OBJ, k=k_best, calibrated=bool(use_cal),
                      oof_mcc=float(score), single_oof_mcc=float(single),
                      gain=float(score - single),
                      configs=[done[r].params for r in range(k_best)],
                      blocks=[[b for b in BLOCK_NAMES if done[r].params.get(f"use_{b}")]
                              for r in range(k_best)],
                      use_esm=[bool(done[r].params.get("use_ESM")) for r in range(k_best)])

json.dump(out, open(os.path.join(ROOT, f"artifacts/hybrid_ensemble_{OBJ}.json"), "w"), indent=2)
print(f"\n[saved] artifacts/hybrid_ensemble_{OBJ}.json")
