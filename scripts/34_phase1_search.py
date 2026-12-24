"""Phases 1 and 4 - expanded search on the known-good descriptor space.

Search space
  descriptor blocks   layer-restricted to the families that won the 60-trial
                      search, each independently switchable
  BIOPHYS block       optional (Phase 4): secondary-structure propensity,
                      net charge at pH 7.4, isoelectric point, aliphatic and
                      Boman indices, helical/sheet moments
  INTERACT block      optional (Phase 1): pairwise products and ratios among the
                      top-10 SHAP-ranked features
  classifier          LGBM / XGB / HistGB / CatBoost, with hyperparameters
  class weighting     optional, for the layer-2 imbalance (Phase 3)

Objective: mean MCC over the homology-aware folds (greedy CD-HIT >= 0.7).
Secondary partitions are scored for the winner only, never optimised against.

Phases 1 and 4 run as ONE study with BIOPHYS as a switch, so the question
"do the new biophysical features help?" is answered by comparing the best trial
with the block against the best trial without it, on identical folds.

TRAINING DATA ONLY. The independent test files are never opened here.
"""
import os, sys, json, pickle, time, itertools, warnings
import numpy as np
import optuna
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import descriptors as ds
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import matthews_corrcoef
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

SEED = 0
N_TRIALS = int(os.environ.get("P1_TRIALS", "250"))
PRIMARY = "greedy0.7"
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
SHP = json.load(open(os.path.join(ROOT, "artifacts/shap_interactions.json")))
DB = "sqlite:///" + os.path.join(ROOT, "artifacts/optuna_phase1.db")

CANDIDATES = {"layer1": ["DPC", "KMER3", "PseAAC", "PhysChem"],
              "layer2": ["AAC", "CTD", "PseAAC", "LENGTH"]}


def build_blocks(seqs, wanted):
    """Return {block: (matrix, names)} for every candidate block."""
    out = {}
    for b in wanted:
        if b == "AAC":
            out[b] = (ds.aac(seqs), [f"AAC_{a}" for a in ds.AA])
        elif b == "DPC":
            out[b] = (ds.dpc(seqs), [f"DPC_{a}{c}" for a in ds.AA for c in ds.AA])
        elif b == "KMER3":
            m, v = ds.kmer(seqs, 3, top=400)
            out[b] = (m, [f"K3_{w}" for w in v])
        elif b == "CTD":
            m = ds.ctd(seqs)
            out[b] = (m, [f"CTD_{i}" for i in range(m.shape[1])])
        elif b == "PseAAC":
            m = ds.pseaac(seqs)
            out[b] = (m, [f"Pse_{i}" for i in range(m.shape[1])])
        elif b == "PhysChem":
            out[b] = (ds.physchem(seqs), [f"PC_{n}" for n in ds.PHYSCHEM_NAMES])
        elif b == "LENGTH":
            out[b] = (ds.length(seqs), ["LENGTH"])
        elif b == "BIOPHYS":
            out[b] = (ds.biophys(seqs), [f"BIO_{n}" for n in ds.BIOPHYS_NAMES])
    return out


def make_clf(trial, pos_weight):
    fam = trial.suggest_categorical("model", ["LGBM", "XGB", "HistGB", "CatBoost"])
    bal = trial.suggest_categorical("balanced", [True, False])
    w = pos_weight if bal else 1.0
    if fam == "LGBM":
        return LGBMClassifier(
            n_estimators=trial.suggest_int("lgb_n", 200, 1200, step=100),
            num_leaves=trial.suggest_int("lgb_leaves", 7, 127),
            learning_rate=trial.suggest_float("lgb_lr", 0.005, 0.3, log=True),
            feature_fraction=trial.suggest_float("lgb_ff", 0.2, 1.0),
            bagging_fraction=trial.suggest_float("lgb_bf", 0.5, 1.0), bagging_freq=1,
            min_child_samples=trial.suggest_int("lgb_mcs", 3, 60),
            reg_lambda=trial.suggest_float("lgb_l2", 1e-3, 30, log=True),
            scale_pos_weight=w, n_jobs=-1, random_state=SEED, verbose=-1)
    if fam == "XGB":
        return XGBClassifier(
            n_estimators=trial.suggest_int("xgb_n", 200, 1200, step=100),
            max_depth=trial.suggest_int("xgb_depth", 2, 10),
            learning_rate=trial.suggest_float("xgb_lr", 0.005, 0.3, log=True),
            subsample=trial.suggest_float("xgb_sub", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("xgb_col", 0.2, 1.0),
            min_child_weight=trial.suggest_int("xgb_mcw", 1, 20),
            reg_lambda=trial.suggest_float("xgb_l2", 1e-3, 30, log=True),
            gamma=trial.suggest_float("xgb_gamma", 0.0, 5.0),
            scale_pos_weight=w, n_jobs=-1, random_state=SEED,
            eval_metric="logloss", verbosity=0)
    if fam == "HistGB":
        return HistGradientBoostingClassifier(
            max_iter=trial.suggest_int("hgb_n", 200, 1000, step=100),
            learning_rate=trial.suggest_float("hgb_lr", 0.005, 0.3, log=True),
            max_leaf_nodes=trial.suggest_int("hgb_leaves", 7, 127),
            min_samples_leaf=trial.suggest_int("hgb_msl", 5, 60),
            l2_regularization=trial.suggest_float("hgb_l2", 1e-3, 30, log=True),
            class_weight="balanced" if bal else None, random_state=SEED)
    return CatBoostClassifier(
        iterations=trial.suggest_int("cat_n", 200, 1200, step=100),
        depth=trial.suggest_int("cat_depth", 3, 9),
        learning_rate=trial.suggest_float("cat_lr", 0.005, 0.3, log=True),
        l2_leaf_reg=trial.suggest_float("cat_l2", 1e-2, 30, log=True),
        scale_pos_weight=w, random_seed=SEED, verbose=0, thread_count=-1,
        allow_writing_files=False)


results = {}
ONLY = os.environ.get("P1_LAYER")          # run a single layer in its own process
for layer in (["layer1", "layer2"] if not ONLY else [ONLY]):
    B = BENCH[layer]
    seqs, y = B["train_seq"], B["y_train"]
    folds = B["folds"][PRIMARY]
    pw = float((y == 0).sum() / max((y == 1).sum(), 1))
    cand = CANDIDATES[layer] + ["BIOPHYS"]
    blk = build_blocks(seqs, cand)
    names_all = sum([blk[b][1] for b in cand], [])
    full = np.hstack([blk[b][0] for b in cand]).astype(np.float32)
    name_to_col = {n: i for i, n in enumerate(names_all)}

    # interaction columns, built by NAME from the SHAP ranking
    top = [n for n in SHP[layer]["top_names"] if n in name_to_col]
    pairs = list(itertools.combinations(top, 2))
    inter, inter_names = [], []
    for a, b in pairs:
        ca, cb = full[:, name_to_col[a]], full[:, name_to_col[b]]
        inter.append(ca * cb); inter_names.append(f"{a}*{b}")
        inter.append(ca / (np.abs(cb) + 1e-6)); inter_names.append(f"{a}/{b}")
    INTER = np.column_stack(inter).astype(np.float32) if inter else np.zeros((len(y), 0), np.float32)

    print(f"\n{'='*104}\n{layer}: n={len(y)} pos={int(y.sum())} neg={int((1-y).sum())}  "
          f"pos_weight={pw:.3f}\n  candidate blocks: {cand}\n"
          f"  interaction columns available: {INTER.shape[1]} "
          f"(from {len(top)} SHAP-ranked features)\n"
          f"  objective: mean MCC over {len(folds)} {PRIMARY} folds, {N_TRIALS} trials\n"
          f"{'='*104}", flush=True)

    def assemble(params):
        chosen = [b for b in cand if params.get(f"use_{b}", False)]
        if not chosen:
            chosen = [CANDIDATES[layer][0]]
        parts = [blk[b][0] for b in chosen]
        if params.get("use_INTERACT", False) and INTER.shape[1]:
            parts.append(INTER)
        return np.hstack(parts).astype(np.float32), chosen

    def objective(trial):
        for b in cand:
            trial.suggest_categorical(f"use_{b}", [True, False])
        trial.suggest_categorical("use_INTERACT", [True, False])
        X, chosen = assemble(trial.params)
        clf = make_clf(trial, pw)
        sc = []
        for tr, te in folds:
            tr, te = np.array(tr), np.array(te)
            m = clone(clf).fit(X[tr], y[tr])
            sc.append(matthews_corrcoef(y[te], (m.predict_proba(X[te])[:, 1] >= .5).astype(int)))
        trial.set_user_attr("blocks", chosen)
        trial.set_user_attr("dim", int(X.shape[1]))
        trial.set_user_attr("sd", float(np.std(sc)))
        return float(np.mean(sc))

    study = optuna.create_study(direction="maximize", study_name=f"p1_{layer}",
                                storage=DB, load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=SEED,
                                                                   n_startup_trials=30))
    done = len([t for t in study.trials if t.state.name == "COMPLETE"])
    t0 = time.time()
    if N_TRIALS - done > 0:
        study.optimize(objective, n_trials=N_TRIALS - done, show_progress_bar=False)
    comp = [t for t in study.trials if t.state.name == "COMPLETE"]
    bt = study.best_trial
    print(f"\n  BEST  MCC {bt.value:.4f} +/- {bt.user_attrs['sd']:.3f}   "
          f"{bt.params['model']}  blocks={bt.user_attrs['blocks']}  "
          f"interact={bt.params.get('use_INTERACT')}  balanced={bt.params.get('balanced')}  "
          f"dim={bt.user_attrs['dim']}   ({time.time()-t0:.0f}s, {len(comp)} trials)")

    def best_where(pred):
        s = [t for t in comp if pred(t)]
        return max(s, key=lambda t: t.value) if s else None

    rep = {}
    for tag, pred in (("with BIOPHYS", lambda t: t.params.get("use_BIOPHYS")),
                      ("without BIOPHYS", lambda t: not t.params.get("use_BIOPHYS")),
                      ("with INTERACT", lambda t: t.params.get("use_INTERACT")),
                      ("without INTERACT", lambda t: not t.params.get("use_INTERACT")),
                      ("balanced weights", lambda t: t.params.get("balanced")),
                      ("unweighted", lambda t: not t.params.get("balanced"))):
        b = best_where(pred)
        rep[tag] = dict(mcc=float(b.value), n=len([t for t in comp if pred(t)]),
                        model=b.params["model"]) if b else None
        if b:
            print(f"    best {tag:20s} MCC {b.value:.4f}  ({rep[tag]['n']:3d} trials, "
                  f"{b.params['model']})")
    for fam in ("LGBM", "XGB", "HistGB", "CatBoost"):
        b = best_where(lambda t, f=fam: t.params.get("model") == f)
        if b:
            rep[f"family:{fam}"] = dict(mcc=float(b.value),
                                        n=len([t for t in comp if t.params.get("model") == fam]))
            print(f"    best family {fam:10s} MCC {b.value:.4f}  "
                  f"({rep[f'family:{fam}']['n']} trials)")

    # score the winner on the secondary partitions (never optimised against)
    Xb, chosen = assemble(bt.params)
    clfb = make_clf(optuna.trial.FixedTrial(bt.params), pw)
    per = {}
    for pname in ("random", "greedy0.9", PRIMARY, "greedy0.5"):
        sc = []
        for tr, te in B["folds"][pname]:
            tr, te = np.array(tr), np.array(te)
            m = clone(clfb).fit(Xb[tr], y[tr])
            sc.append(matthews_corrcoef(y[te], (m.predict_proba(Xb[te])[:, 1] >= .5).astype(int)))
        per[pname] = dict(MCC=float(np.mean(sc)), MCC_sd=float(np.std(sc)))
        print(f"    [{pname:10s}] MCC {np.mean(sc):.4f} +/- {np.std(sc):.3f}", flush=True)

    results[layer] = dict(best_mcc=float(bt.value), params=bt.params,
                          blocks=bt.user_attrs["blocks"], dim=bt.user_attrs["dim"],
                          use_interact=bool(bt.params.get("use_INTERACT")),
                          use_biophys=bool(bt.params.get("use_BIOPHYS")),
                          balanced=bool(bt.params.get("balanced")),
                          n_trials=len(comp), per_partition=per, comparisons=rep)
    try:
        imp = optuna.importance.get_param_importances(study)
        results[layer]["importance"] = {k: float(v) for k, v in list(imp.items())[:10]}
        print("    importance: " + ", ".join(f"{k} {v:.2f}" for k, v in list(imp.items())[:6]))
    except Exception:
        pass

outp = os.path.join(ROOT, "artifacts/phase1_best.json")
if os.path.exists(outp):                    # merge, so parallel layer runs do not clobber
    try:
        prev = json.load(open(outp))
        prev.update(results); results = prev
    except Exception:
        pass
json.dump(results, open(outp, "w"), indent=2)
print(f"\n[saved] artifacts/phase1_best.json")
