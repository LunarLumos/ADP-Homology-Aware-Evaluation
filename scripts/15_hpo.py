"""Phase 11 - hyperparameter optimisation with Optuna.

Objective: mean MCC under the homology-aware partition (greedy CD-HIT >=0.7),
computed on TRAINING DATA ONLY.  An inner cluster-grouped split provides the
early-stopping signal, so no fold's held-out peptides influence its own training.

The independent test files are never opened here.
"""
import os, sys, json, pickle, time, warnings
import numpy as np
import torch
import optuna
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import descriptors as ds
import models as M
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import matthews_corrcoef

SEED = 0
DEV = "mps" if torch.backends.mps.is_available() else "cpu"
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
ESM = pickle.load(open(os.path.join(ROOT, "artifacts/esm_esm2_t33_650M_UR50D.pkl"), "rb"))
EDIM = ESM["dim"]
PARTITION = "greedy0.7"
N_TRIALS = int(os.environ.get("HPO_TRIALS", "30"))
FOLDS_USED = 5          # subset of folds, to keep the search affordable


def prep(layer):
    B = BENCH[layer]
    seqs, y = B["train_seq"], B["y_train"]
    n = len(seqs)
    per = np.zeros((n, M.MAXLEN, EDIM), dtype=np.float32)
    msk = np.ones((n, M.MAXLEN), dtype=bool)
    for i, s in enumerate(seqs):
        r = ESM["per_res"][s].astype(np.float32)
        L = min(len(s), M.MAXLEN)
        per[i, :L] = r[:L]
        msk[i, :L] = False
    pc = ds.physchem(seqs)
    pc = (pc - pc.mean(0)) / (pc.std(0) + 1e-8)
    return (B, seqs, y, torch.tensor(per), torch.tensor(msk),
            torch.tensor(pc.astype(np.float32)), torch.tensor(y))


def batches(T, y, idx, bs, shuffle=False):
    idx = np.array(idx)
    if shuffle:
        idx = np.random.permutation(idx)
    return [[t[idx[i:i + bs]] for t in T] + [y[idx[i:i + bs]]]
            for i in range(0, len(idx), bs)]


best_cfgs = {}
for layer in ("layer1", "layer2"):
    B, seqs, y, per, msk, pc, yt = prep(layer)
    groups = B["clusters_train"][("greedy", 0.7)]
    folds = B["folds"][PARTITION][:FOLDS_USED]
    T = [per, msk, pc]
    print(f"\n{'='*104}\n{layer}  Optuna search, {N_TRIALS} trials, {len(folds)} folds "
          f"of the {PARTITION} partition\n{'='*104}", flush=True)

    def objective(trial):
        kw = dict(
            d=trial.suggest_categorical("d", [64, 96, 128, 192]),
            heads=trial.suggest_categorical("heads", [2, 4, 8]),
            layers=trial.suggest_int("layers", 1, 3),
            ff=trial.suggest_categorical("ff", [128, 256, 512]),
            drop=trial.suggest_float("drop", 0.1, 0.5),
            use_conv=trial.suggest_categorical("use_conv", [True, False]),
            use_encoder=trial.suggest_categorical("use_encoder", [True, False]),
            use_attnpool=trial.suggest_categorical("use_attnpool", [True, False]),
            use_physchem=trial.suggest_categorical("use_physchem", [True, False]),
        )
        if kw["d"] % kw["heads"]:
            raise optuna.TrialPruned()
        lr = trial.suggest_float("lr", 1e-4, 5e-3, log=True)
        wd = trial.suggest_float("wd", 1e-4, 1e-1, log=True)
        bs = trial.suggest_categorical("batch", [32, 64, 128])
        scores = []
        for tr, te in folds:
            tr, te = np.array(tr), np.array(te)
            gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
            a, b = next(gss.split(tr, y[tr], groups=groups[tr]))
            tr_i, va_i = tr[a], tr[b]
            if len(set(y[va_i].tolist())) < 2:
                tr_i, va_i = tr[:int(.85 * len(tr))], tr[int(.85 * len(tr)):]
            pw = max((y[tr_i] == 0).sum() / max((y[tr_i] == 1).sum(), 1), 1e-3)
            p, yy, _, _, _ = M.train_eval(
                lambda: M.Proposed(EDIM, n_phys=pc.shape[1], **kw),
                batches(T, yt, tr_i, bs, True), batches(T, yt, va_i, 128),
                batches(T, yt, te, 128), pw, DEV,
                epochs=40, lr=lr, wd=wd, patience=6, seed=SEED)
            if not np.isfinite(p).all():
                raise optuna.TrialPruned()
            scores.append(matthews_corrcoef(yy, (p >= .5).astype(int)))
        return float(np.mean(scores))

    # SQLite-backed so an interrupted search resumes instead of restarting
    storage = "sqlite:///" + os.path.join(ROOT, "artifacts/optuna.db")
    study = optuna.create_study(direction="maximize", study_name=f"adp_{layer}",
                                storage=storage, load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=SEED))
    remaining = max(0, N_TRIALS - len([t for t in study.trials
                                       if t.state.name == "COMPLETE"]))
    print(f"  {len(study.trials)} trials already stored; running {remaining} more", flush=True)
    t0 = time.time()
    if remaining:
        study.optimize(objective, n_trials=remaining, show_progress_bar=False)
    print(f"  best MCC {study.best_value:.4f}   ({time.time()-t0:.0f}s, "
          f"{len(study.trials)} trials)")
    print(f"  best params: {json.dumps(study.best_params)}")

    bp = dict(study.best_params)
    arch = {k: bp.pop(k) for k in ("d", "heads", "layers", "ff", "drop", "use_conv",
                                   "use_encoder", "use_attnpool", "use_physchem")}
    best_cfgs[layer] = dict(proposed_kwargs=arch, train=bp, hpo_mcc=float(study.best_value),
                            n_trials=len(study.trials))

    # Re-score the tuned configuration on ALL folds of every partition, so that it is
    # directly comparable with the baselines (which were scored on 10 folds).
    import stats as S
    for part in ("random", "greedy0.9", "greedy0.7", "greedy0.5"):
        sc = []
        for tr, te in B["folds"][part]:
            tr, te = np.array(tr), np.array(te)
            gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
            a, b = next(gss.split(tr, y[tr], groups=groups[tr]))
            tr_i, va_i = tr[a], tr[b]
            if len(set(y[va_i].tolist())) < 2:
                tr_i, va_i = tr[:int(.85 * len(tr))], tr[int(.85 * len(tr)):]
            pw = max((y[tr_i] == 0).sum() / max((y[tr_i] == 1).sum(), 1), 1e-3)
            p, yy, _, _, _ = M.train_eval(
                lambda: M.Proposed(EDIM, n_phys=pc.shape[1], **arch),
                batches(T, yt, tr_i, bp.get("batch", 64), True),
                batches(T, yt, va_i, 128), batches(T, yt, te, 128), pw, DEV,
                epochs=50, lr=bp.get("lr", 1e-3), wd=bp.get("wd", 1e-2),
                patience=8, seed=SEED)
            sc.append(S.all_metrics(yy, p))
        agg = {k: float(np.nanmean([r[k] for r in sc])) for k in sc[0]}
        sd = {k: float(np.nanstd([r[k] for r in sc])) for k in sc[0]}
        best_cfgs[layer].setdefault("full_cv", {})[part] = dict(
            **agg, **{k + "_sd": v for k, v in sd.items()}, n_folds=len(sc))
        print(f"    tuned config, all folds [{part:10s}]  MCC {agg['MCC']:.3f}±{sd['MCC']:.3f}"
              f"  AUC {agg['AUC']:.3f}  PRAUC {agg['PRAUC']:.3f}", flush=True)

    # importance, for the manuscript's tuning discussion
    try:
        imp = optuna.importance.get_param_importances(study)
        print("  parameter importance: " +
              ", ".join(f"{k} {v:.2f}" for k, v in list(imp.items())[:6]))
        best_cfgs[layer]["param_importance"] = {k: float(v) for k, v in imp.items()}
    except Exception:
        pass

json.dump(best_cfgs, open(os.path.join(ROOT, "artifacts/hpo_best.json"), "w"), indent=2)
print(f"\n[saved] artifacts/hpo_best.json")
