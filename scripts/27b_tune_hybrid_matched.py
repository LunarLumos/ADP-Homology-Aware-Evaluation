"""Matched-protocol arm - tune the hybrid family under ADP-Fuse's OWN protocol.

Identical search to 27_tune_hybrid.py except the objective is MCC under RANDOM
10-fold CV, which is what ADP-Fuse used. This is the fair head-to-head: it asks
whether a tuned hybrid beats their reported number on their own terms, before
the protocol is changed.

Reported alongside the homology-aware arm, never instead of it. The pair is the
argument: under the original protocol methods look strong; under a corrected one
every method including ours drops.

Objective is selected by the HYBRID_OBJECTIVE environment variable.

Phase 11 (second pass) - tune the CLASSICAL/HYBRID model family.

The first Optuna pass spent all its budget on the neural architecture and lost to
untuned descriptor models. This pass searches the family that actually wins:
descriptor blocks and frozen ESM-2 embeddings, jointly, with the classifier and
its hyperparameters.

Search space
    which descriptor blocks to include        (7 binary choices)
    whether to add frozen ESM-2 650M          (+ optional PCA, fitted per fold)
    classifier family                          XGB / LGBM / HistGB / RF / ExtraTrees
    the classifier's hyperparameters

Objective: mean MCC over the homology-aware folds (greedy CD-HIT >= 0.7). Random
split MCC is recorded for every trial but never optimised against.

No torch import: ESM embeddings are read from the precomputed pickle as plain
numpy, which keeps LightGBM's OpenMP runtime alone in this process.

TRAINING DATA ONLY. The independent test files are never opened here.
"""
import os, sys, json, pickle, time, warnings
import numpy as np
import optuna
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import descriptors as ds
import stats as S
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier)
from sklearn.metrics import matthews_corrcoef
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

SEED = 0
N_TRIALS = int(os.environ.get("HYBRID_TRIALS", "60"))
PRIMARY = os.environ.get("HYBRID_OBJECTIVE", "greedy0.7")
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
ESM = pickle.load(open(os.path.join(ROOT, "artifacts/esm_esm2_t33_650M_UR50D.pkl"), "rb"))
BLOCK_NAMES = ["AAC", "DPC", "KMER3", "CTD", "PseAAC", "PhysChem", "LENGTH"]


def make_clf(trial):
    fam = trial.suggest_categorical("model", ["XGB", "LGBM", "HistGB", "RF", "ET"])
    if fam == "XGB":
        return XGBClassifier(
            n_estimators=trial.suggest_int("xgb_n", 200, 900, step=100),
            max_depth=trial.suggest_int("xgb_depth", 3, 9),
            learning_rate=trial.suggest_float("xgb_lr", 0.01, 0.3, log=True),
            subsample=trial.suggest_float("xgb_sub", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("xgb_col", 0.3, 1.0),
            min_child_weight=trial.suggest_int("xgb_mcw", 1, 10),
            reg_lambda=trial.suggest_float("xgb_l2", 1e-3, 10, log=True),
            n_jobs=-1, random_state=SEED, eval_metric="logloss", verbosity=0)
    if fam == "LGBM":
        return LGBMClassifier(
            n_estimators=trial.suggest_int("lgb_n", 200, 900, step=100),
            num_leaves=trial.suggest_int("lgb_leaves", 15, 127),
            learning_rate=trial.suggest_float("lgb_lr", 0.01, 0.3, log=True),
            feature_fraction=trial.suggest_float("lgb_ff", 0.3, 1.0),
            bagging_fraction=trial.suggest_float("lgb_bf", 0.6, 1.0),
            bagging_freq=1,
            min_child_samples=trial.suggest_int("lgb_mcs", 5, 40),
            reg_lambda=trial.suggest_float("lgb_l2", 1e-3, 10, log=True),
            n_jobs=-1, random_state=SEED, verbose=-1)
    if fam == "HistGB":
        return HistGradientBoostingClassifier(
            max_iter=trial.suggest_int("hgb_n", 200, 800, step=100),
            learning_rate=trial.suggest_float("hgb_lr", 0.01, 0.3, log=True),
            max_leaf_nodes=trial.suggest_int("hgb_leaves", 15, 100),
            l2_regularization=trial.suggest_float("hgb_l2", 1e-3, 10, log=True),
            random_state=SEED)
    kw = dict(n_estimators=trial.suggest_int("rf_n", 300, 1200, step=100),
              max_features=trial.suggest_float("rf_mf", 0.05, 0.8),
              min_samples_leaf=trial.suggest_int("rf_msl", 1, 8),
              n_jobs=-1, random_state=SEED)
    return RandomForestClassifier(**kw) if fam == "RF" else ExtraTreesClassifier(**kw)


results = {}
for layer in ("layer1", "layer2"):
    B = BENCH[layer]
    seqs, y = B["train_seq"], B["y_train"]
    blocks, _ = ds.build(seqs)
    esm = np.stack([ESM["mean"][s] for s in seqs]).astype(np.float32)
    folds = {k: B["folds"][k] for k in ("random", "greedy0.9", PRIMARY, "greedy0.5")}
    print(f"\n{'='*104}\n{layer}: {len(y)} peptides, {N_TRIALS} trials, objective = MCC on "
          f"{PRIMARY} ({len(folds[PRIMARY])} folds)\n{'='*104}", flush=True)

    def build_X(trial_or_params):
        g = (trial_or_params.suggest_categorical if hasattr(trial_or_params, "suggest_categorical")
             else (lambda k, v: trial_or_params[k]))
        chosen = [b for b in BLOCK_NAMES if g(f"use_{b}", [True, False])]
        use_esm = g("use_ESM", [True, False])
        if not chosen and not use_esm:
            chosen = ["AAC"]
        parts = [blocks[b] for b in chosen]
        npca = 0
        if use_esm:
            npca = g("esm_pca", [0, 64, 128, 256])
            parts.append(esm)
        return np.hstack(parts).astype(np.float32), chosen, use_esm, npca, esm.shape[1]

    def score(X, clf, fold_list, npca, n_esm):
        mccs = []
        for tr, te in fold_list:
            tr, te = np.array(tr), np.array(te)
            Xtr, Xte = X[tr], X[te]
            if npca:
                # PCA is fitted inside each fold, never on held-out data
                d = X.shape[1] - n_esm
                p = PCA(n_components=min(npca, len(tr) - 1, n_esm), random_state=SEED)
                Etr = p.fit_transform(Xtr[:, d:])
                Ete = p.transform(Xte[:, d:])
                Xtr = np.hstack([Xtr[:, :d], Etr])
                Xte = np.hstack([Xte[:, :d], Ete])
            from sklearn.base import clone
            m = clone(clf).fit(Xtr, y[tr])
            mccs.append(matthews_corrcoef(y[te], (m.predict_proba(Xte)[:, 1] >= .5).astype(int)))
        return float(np.mean(mccs)), float(np.std(mccs))

    def objective(trial):
        X, chosen, use_esm, npca, n_esm = build_X(trial)
        clf = make_clf(trial)
        m, sd = score(X, clf, folds[PRIMARY], npca, n_esm)
        trial.set_user_attr("blocks", chosen)
        trial.set_user_attr("use_esm", bool(use_esm))
        trial.set_user_attr("esm_pca", int(npca))
        trial.set_user_attr("sd", sd)
        trial.set_user_attr("dim", int(X.shape[1]))
        return m

    storage = "sqlite:///" + os.path.join(ROOT, f"artifacts/optuna_hybrid_{PRIMARY}.db")
    study = optuna.create_study(direction="maximize", study_name=f"hybrid_{PRIMARY}_{layer}",
                                storage=storage, load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    done = len([t for t in study.trials if t.state.name == "COMPLETE"])
    t0 = time.time()
    if N_TRIALS - done > 0:
        study.optimize(objective, n_trials=N_TRIALS - done, show_progress_bar=False)
    bt = study.best_trial
    print(f"  best {PRIMARY} MCC {bt.value:.4f} ± {bt.user_attrs['sd']:.3f}   "
          f"({time.time()-t0:.0f}s, {len(study.trials)} trials)")
    print(f"  blocks: {bt.user_attrs['blocks']}  ESM: {bt.user_attrs['use_esm']}"
          f"  pca: {bt.user_attrs['esm_pca']}  dim: {bt.user_attrs['dim']}")
    print(f"  model: {bt.params.get('model')}")

    # re-score the winner on every partition, for the comparison table
    X, chosen, use_esm, npca, n_esm = build_X(bt.params)
    clf = make_clf(optuna.trial.FixedTrial(bt.params))
    per_part = {}
    for pname, fl in folds.items():
        m, sd = score(X, clf, fl, npca, n_esm)
        per_part[pname] = dict(MCC=m, MCC_sd=sd)
        print(f"    [{pname:10s}] MCC {m:.3f} ± {sd:.3f}", flush=True)

    results[layer] = dict(best_mcc=float(bt.value), params=bt.params,
                          blocks=bt.user_attrs["blocks"], use_esm=bt.user_attrs["use_esm"],
                          esm_pca=bt.user_attrs["esm_pca"], dim=bt.user_attrs["dim"],
                          per_partition=per_part, n_trials=len(study.trials))
    try:
        imp = optuna.importance.get_param_importances(study)
        results[layer]["importance"] = {k: float(v) for k, v in list(imp.items())[:8]}
        print("  importance: " + ", ".join(f"{k} {v:.2f}" for k, v in list(imp.items())[:6]))
    except Exception:
        pass

json.dump(results, open(os.path.join(ROOT, f"artifacts/hybrid_best_{PRIMARY}.json"), "w"), indent=2)
print(f"\n[saved] artifacts/hybrid_best_{PRIMARY}.json")
