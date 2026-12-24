"""Finalise the layer-1 Phase 1 result from the Optuna database.

The layer-1 search was stopped deliberately at 133 of 250 planned trials, having
gone 94 consecutive trials without improvement. Its process therefore never
reached the code that writes artifacts/phase1_best.json, so this script
reconstructs that entry from the database: it recovers the best trial, re-scores
its configuration on every partition, and records the early-stop honestly
alongside the result.

The stop is reported as a plateau-based early termination, not as a completed
250-trial search. artifacts/phase1_layer1_stop_record.json holds the audit trail.

TRAINING DATA ONLY.
"""
import os, sys, json, pickle, itertools, warnings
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
LAYER = os.environ.get("FIN_LAYER", "layer1")
PRIMARY = "greedy0.7"
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
SHP = json.load(open(os.path.join(ROOT, "artifacts/shap_interactions.json")))
DB = "sqlite:///" + os.path.join(ROOT, "artifacts/optuna_phase1.db")
CANDIDATES = {"layer1": ["DPC", "KMER3", "PseAAC", "PhysChem"],
              "layer2": ["AAC", "CTD", "PseAAC", "LENGTH"]}

sys.path.insert(0, os.path.join(ROOT, "scripts"))
from importlib import import_module
_p1 = import_module("34_phase1_search") if False else None   # avoid re-running the search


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


B = BENCH[LAYER]
seqs, y = B["train_seq"], B["y_train"]
pw = float((y == 0).sum() / max((y == 1).sum(), 1))
cand = CANDIDATES[LAYER] + ["BIOPHYS"]
blk = build_blocks(seqs, cand)
names_all = sum([blk[b][1] for b in cand], [])
full = np.hstack([blk[b][0] for b in cand]).astype(np.float32)
n2c = {n: i for i, n in enumerate(names_all)}
top = [n for n in SHP[LAYER]["top_names"] if n in n2c]
inter = []
for a, b in itertools.combinations(top, 2):
    ca, cb = full[:, n2c[a]], full[:, n2c[b]]
    inter += [ca * cb, ca / (np.abs(cb) + 1e-6)]
INTER = np.column_stack(inter).astype(np.float32) if inter else np.zeros((len(y), 0), np.float32)

study = optuna.load_study(study_name=f"p1_{LAYER}", storage=DB)
comp = [t for t in study.trials if t.state.name == "COMPLETE"]
bt = study.best_trial
chosen = [b for b in cand if bt.params.get(f"use_{b}", False)] or [CANDIDATES[LAYER][0]]
parts = [blk[b][0] for b in chosen]
if bt.params.get("use_INTERACT") and INTER.shape[1]:
    parts.append(INTER)
X = np.hstack(parts).astype(np.float32)

print(f"{'='*100}\n{LAYER}: finalising from the Optuna database\n{'='*100}")
print(f"  completed trials : {len(comp)} (of 250 planned)")
print(f"  best MCC         : {bt.value:.4f}")
print(f"  configuration    : {bt.params['model']}  blocks={chosen}  "
      f"interact={bool(bt.params.get('use_INTERACT'))}  "
      f"biophys={bool(bt.params.get('use_BIOPHYS'))}  "
      f"balanced={bool(bt.params.get('balanced'))}  dim={X.shape[1]}")

clf = rebuild(bt.params, pw)
per = {}
for pname in ("random", "greedy0.9", PRIMARY, "greedy0.5"):
    sc = []
    for tr, te in B["folds"][pname]:
        tr, te = np.array(tr), np.array(te)
        m = clone(clf).fit(X[tr], y[tr])
        sc.append(matthews_corrcoef(y[te], (m.predict_proba(X[te])[:, 1] >= .5).astype(int)))
    per[pname] = dict(MCC=float(np.mean(sc)), MCC_sd=float(np.std(sc)))
    print(f"    [{pname:10s}] MCC {np.mean(sc):.4f} +/- {np.std(sc):.3f}", flush=True)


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
    b_ = best_where(pred)
    if b_:
        rep[tag] = dict(mcc=float(b_.value), n=len([t for t in comp if pred(t)]),
                        model=b_.params["model"])
        print(f"    best {tag:20s} MCC {b_.value:.4f}  ({rep[tag]['n']:3d} trials)")
for fam in ("LGBM", "XGB", "HistGB", "CatBoost"):
    b_ = best_where(lambda t, f=fam: t.params.get("model") == f)
    if b_:
        n = len([t for t in comp if t.params.get("model") == fam])
        rep[f"family:{fam}"] = dict(mcc=float(b_.value), n=n)
        print(f"    best family {fam:10s} MCC {b_.value:.4f}  ({n} trials)")

stop = {}
p_ = os.path.join(ROOT, f"artifacts/phase1_{LAYER}_stop_record.json")
if os.path.exists(p_):
    stop = json.load(open(p_))

entry = dict(best_mcc=float(bt.value), params=bt.params, blocks=chosen,
             dim=int(X.shape[1]),
             use_interact=bool(bt.params.get("use_INTERACT")),
             use_biophys=bool(bt.params.get("use_BIOPHYS")),
             balanced=bool(bt.params.get("balanced")),
             n_trials=len(comp), per_partition=per, comparisons=rep,
             early_stopped=bool(stop.get("stopped_early", False)),
             planned_trials=stop.get("planned_trials", 250),
             stop_reason=stop.get("stop_reason"),
             trials_flat_at_stop=stop.get("trials_flat_at_stop"))
try:
    imp = optuna.importance.get_param_importances(study)
    entry["importance"] = {k: float(v) for k, v in list(imp.items())[:10]}
    print("    importance: " + ", ".join(f"{k} {v:.2f}" for k, v in list(imp.items())[:6]))
except Exception:
    pass

outp = os.path.join(ROOT, "artifacts/phase1_best.json")
allres = json.load(open(outp)) if os.path.exists(outp) else {}
allres[LAYER] = entry
json.dump(allres, open(outp, "w"), indent=2)
print(f"\n  early stop recorded: {entry['early_stopped']} "
      f"({entry['n_trials']}/{entry['planned_trials']} trials, "
      f"{entry['trials_flat_at_stop']} flat)")
print(f"[saved] artifacts/phase1_best.json [{LAYER}]")
