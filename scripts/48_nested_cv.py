"""Post-review (Reviewer 1, comment 1) - NESTED cross-validation of the hybrid search.

What the reviewer asked
    Whether an independent outer cross-validation was used to evaluate the models
    after hyperparameter tuning, and how optimistic the reported estimates may be.

What the original pipeline did
    27_tune_hybrid.py and 27b_tune_hybrid_matched.py choose the descriptor blocks,
    the classifier family and its hyperparameters by maximising mean MCC over ten
    folds, and then report that maximum as the cross-validated score. The figure is
    the best of 60 trials on the very folds it is reported on. It is a selection
    result, not an estimate of how the selected model generalises.

What this script does
    For every outer fold it repeats the IDENTICAL search (same space, same sampler,
    same seed, same trial budget) using the outer-training portion only, with an
    inner cross-validation of the same kind as the outer one (cluster-grouped when
    the outer folds are cluster-grouped, random when they are random). The winner
    is refitted on the outer-training portion and scored once on the outer fold,
    which took no part in choosing it.

    Three numbers are produced per outer fold, on the same ten folds the paper uses:

      reported      the published fixed configuration (artifacts/hybrid_best*.json)
                    scored exactly as the original script scored it. Its mean must
                    reproduce the stored value; that is the replication check.
      fixed_strict  the same configuration, with the 3-mer vocabulary rebuilt from
                    the outer-training portion only. The original built it once
                    from all training peptides, so a held-out fold contributed to
                    choosing which 400 3-mers became features. No labels were
                    involved, but it is separated out here so that its effect is
                    not confused with the effect of nesting.
      nested        the search repeated inside the fold, as described above.

    reported - nested is the optimism of the reported cross-validated score.

Departures from the original search, all stated because they matter
    * The inner loop uses 5 folds where the original objective used 10. This halves
      the cost; it makes each inner training set slightly smaller.
    * ESM-2 embeddings are regenerated for training peptides only by
      48a_esm_train_embeddings.py, with pooling identical to script 12.
    * Standard deviations are population (ddof=0), as everywhere else in this study.
    * Classifiers run single-threaded (NESTED_JOBS=1) with one worker process per
      outer fold; the original search ran one process on all cores. Thread count does
      not enter the model definition, and the `reported` column is checked against
      the stored value to show that it does not change the scores.

TRAINING DATA ONLY. Nothing here reads the held-out files, and no configuration is
re-locked: this is an estimate of optimism, not a new model.
"""
import os, sys, json, pickle, time, warnings, platform
from collections import Counter
import numpy as np
import pandas as pd
import optuna
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import descriptors as ds
import sklearn, lightgbm, xgboost, scipy
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                              HistGradientBoostingClassifier)
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

SEED = 0
N_TRIALS = int(os.environ.get("NESTED_TRIALS", "60"))
N_INNER = int(os.environ.get("NESTED_INNER", "5"))
OBJECTIVES = os.environ.get("NESTED_OBJECTIVES", "greedy0.7,random").split(",")
LAYERS = os.environ.get("NESTED_LAYERS", "layer2,layer1").split(",")
ONLY_FOLDS = os.environ.get("NESTED_FOLDS", "")           # e.g. "0,1" for a dry run
TAG = os.environ.get("NESTED_TAG", "")                    # suffix for per-worker outputs
# Threads per classifier. The original search used -1 (all cores). On peptide sets of
# this size one process with ten threads is far slower than ten single-threaded
# processes, so the outer folds are run as separate workers with NESTED_JOBS=1. Set
# OMP_NUM_THREADS to the same value so that HistGradientBoosting follows it.
N_JOBS = int(os.environ.get("NESTED_JOBS", "-1"))
WORKER = os.environ.get("NESTED_WORKER", "") == "1"       # write checkpoints only
BLOCK_NAMES = ["AAC", "DPC", "KMER3", "CTD", "PseAAC", "PhysChem", "LENGTH"]
# the published configuration that each objective produced
PUBLISHED = {"greedy0.7": "artifacts/hybrid_best.json",
             "random": "artifacts/hybrid_best_random.json"}

BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
ESM = pickle.load(open(os.path.join(ROOT, "artifacts/esm_mean_train_650M.pkl"), "rb"))
RES = os.path.join(ROOT, "results")
PARTIAL = os.path.join(RES, f"nested_cv{TAG}_partial.csv")
OOF_PARTIAL = os.path.join(RES, f"nested_cv_oof{TAG}_partial.csv")


# ---- search space: copied verbatim from 27_tune_hybrid.py -------------------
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
            n_jobs=N_JOBS, random_state=SEED, eval_metric="logloss", verbosity=0)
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
            n_jobs=N_JOBS, random_state=SEED, verbose=-1)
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
              n_jobs=N_JOBS, random_state=SEED)
    return RandomForestClassifier(**kw) if fam == "RF" else ExtraTreesClassifier(**kw)


def build_X(trial_or_params, blocks, esm):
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
    return np.hstack(parts).astype(np.float32), chosen, bool(use_esm), int(npca), esm.shape[1]


def fit_predict(X, y, clf, tr, te, npca, n_esm):
    Xtr, Xte = X[tr], X[te]
    if npca:
        d = X.shape[1] - n_esm               # PCA fitted inside the fold only
        p = PCA(n_components=min(npca, len(tr) - 1, n_esm), random_state=SEED)
        Xtr = np.hstack([Xtr[:, :d], p.fit_transform(Xtr[:, d:])])
        Xte = np.hstack([Xte[:, :d], p.transform(Xte[:, d:])])
    return clone(clf).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1]


def mcc_at_half(y, p):
    return float(matthews_corrcoef(y, (p >= .5).astype(int)))


def cv_mean_mcc(X, y, clf, fold_list, npca, n_esm):
    return float(np.mean([mcc_at_half(y[te], fit_predict(X, y, clf, tr, te, npca, n_esm))
                          for tr, te in fold_list]))


def blocks_with_vocab(base, seqs, vocab_from):
    """Per-sequence blocks plus a 3-mer block whose vocabulary comes from `vocab_from`."""
    _, vocab = ds.kmer([seqs[i] for i in vocab_from], 3, top=400)
    k3, _ = ds.kmer(seqs, 3, vocab=vocab)
    out = dict(base)
    out["KMER3"] = k3
    return out


done = pd.read_csv(PARTIAL) if os.path.exists(PARTIAL) else pd.DataFrame()
oof_done = pd.read_csv(OOF_PARTIAL) if os.path.exists(OOF_PARTIAL) else pd.DataFrame()
rows = done.to_dict("records")
oof_rows = oof_done.to_dict("records")
seen = {(r["objective"], r["layer"], int(r["fold"])) for r in rows}
T_START = time.time()

for objective in OBJECTIVES:
    PUB = json.load(open(os.path.join(ROOT, PUBLISHED[objective])))
    for layer in LAYERS:
        B = BENCH[layer]
        seqs, y, ids = B["train_seq"], np.asarray(B["y_train"]), B["train_ids"]
        clu = np.asarray(B["clusters_train"][("greedy", 0.7)])
        outer = [(np.array(tr), np.array(te)) for tr, te in B["folds"][objective]]
        esm = np.stack([ESM["mean"][s] for s in seqs]).astype(np.float32)
        glob_blocks, _ = ds.build(seqs)             # 3-mer vocabulary from ALL training
        base = {k: v for k, v in glob_blocks.items() if k != "KMER3"}
        pub = PUB[layer]
        print(f"\n{'='*108}\n{objective} / {layer}: n={len(y)} pos={int(y.sum())}  "
              f"{len(outer)} outer folds x {N_TRIALS} trials x {N_INNER} inner folds\n"
              f"  published: {pub['params']['model']}  blocks={pub['blocks']}  dim={pub['dim']}  "
              f"stored CV MCC {pub['best_mcc']:.4f}\n{'='*108}", flush=True)

        Xg, _, _, npca_g, n_esm = build_X(pub["params"], glob_blocks, esm)
        clf_pub = make_clf(optuna.trial.FixedTrial(pub["params"]))

        for f, (tr, te) in enumerate(outer):
            if ONLY_FOLDS and str(f) not in ONLY_FOLDS.split(","):
                continue
            if (objective, layer, f) in seen:
                print(f"  fold {f}: already done, skipped", flush=True)
                continue
            t0 = time.time()

            # (a) reported: published configuration, scored as the original did
            p_rep = fit_predict(Xg, y, clf_pub, tr, te, npca_g, n_esm)

            # (b) fixed_strict: same configuration, vocabulary from outer-training only
            fblocks = blocks_with_vocab(base, seqs, tr)
            Xs, _, _, npca_s, _ = build_X(pub["params"], fblocks, esm)
            p_fix = fit_predict(Xs, y, clf_pub, tr, te, npca_s, n_esm)

            # (c) nested: the whole search again, seeing the outer-training portion only
            if objective == "random":
                sp = StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=SEED)
                inner = [(tr[a], tr[b]) for a, b in sp.split(np.zeros(len(tr)), y[tr])]
            else:
                sp = StratifiedGroupKFold(n_splits=N_INNER, shuffle=True, random_state=SEED)
                inner = [(tr[a], tr[b]) for a, b in
                         sp.split(np.zeros(len(tr)), y[tr], groups=clu[tr])]
                assert all(not (set(clu[a]) & set(clu[b])) for a, b in inner)
            assert all(not (set(a) & set(te)) and not (set(b) & set(te)) for a, b in inner)

            def objective_fn(trial):
                X, chosen, use_esm, npca, ne = build_X(trial, fblocks, esm)
                clf = make_clf(trial)
                trial.set_user_attr("blocks", chosen)
                trial.set_user_attr("use_esm", use_esm)
                trial.set_user_attr("esm_pca", npca)
                trial.set_user_attr("dim", int(X.shape[1]))
                return cv_mean_mcc(X, y, clf, inner, npca, ne)

            study = optuna.create_study(direction="maximize",
                                        sampler=optuna.samplers.TPESampler(seed=SEED))
            study.optimize(objective_fn, n_trials=N_TRIALS, show_progress_bar=False)
            bt = study.best_trial
            Xn, chosen, use_esm, npca_n, _ = build_X(bt.params, fblocks, esm)
            p_nest = fit_predict(Xn, y, make_clf(optuna.trial.FixedTrial(bt.params)),
                                 tr, te, npca_n, n_esm)

            two = len(set(y[te].tolist())) > 1
            row = dict(
                objective=objective, layer=layer, fold=f, n_test=len(te),
                n_test_pos=int(y[te].sum()),
                reported_MCC=mcc_at_half(y[te], p_rep),
                fixed_strict_MCC=mcc_at_half(y[te], p_fix),
                nested_MCC=mcc_at_half(y[te], p_nest),
                nested_AUC=float(roc_auc_score(y[te], p_nest)) if two else np.nan,
                reported_AUC=float(roc_auc_score(y[te], p_rep)) if two else np.nan,
                inner_best_MCC=float(bt.value), inner_best_trial=int(bt.number),
                selected_model=bt.params["model"], selected_blocks="+".join(chosen),
                selected_use_esm=use_esm, selected_esm_pca=npca_n,
                selected_dim=int(Xn.shape[1]), selected_params=json.dumps(bt.params),
                n_trials=N_TRIALS, n_inner=N_INNER, seconds=round(time.time() - t0, 1))
            rows.append(row)
            for i, a, b, c in zip(te, p_rep, p_fix, p_nest):
                oof_rows.append(dict(objective=objective, layer=layer, fold=f,
                                     train_id=ids[i], true_label=int(y[i]),
                                     pred_reported=float(a), pred_fixed_strict=float(b),
                                     pred_nested=float(c)))
            pd.DataFrame(rows).to_csv(PARTIAL, index=False)
            pd.DataFrame(oof_rows).to_csv(OOF_PARTIAL, index=False)
            print(f"  fold {f}: reported {row['reported_MCC']:.3f} | fixed_strict "
                  f"{row['fixed_strict_MCC']:.3f} | NESTED {row['nested_MCC']:.3f}   "
                  f"inner best {bt.value:.3f} @trial {bt.number}  ->  {bt.params['model']} "
                  f"{'+'.join(chosen)}{' +ESM' if use_esm else ''} dim={Xn.shape[1]}   "
                  f"({row['seconds']:.0f}s)", flush=True)

if WORKER:
    print(f"\n[worker done] {len(rows)} fold rows in {os.path.basename(PARTIAL)}   "
          f"({time.time()-T_START:.0f}s)")
    raise SystemExit(0)

# ---- summary ----------------------------------------------------------------
df = pd.DataFrame(rows)
oof = pd.DataFrame(oof_rows)
summary = {}
print(f"\n{'='*108}\nSUMMARY   (mean +/- population sd over outer folds)\n{'='*108}")
for (objective, layer), g in df.groupby(["objective", "layer"], sort=False):
    g = g.sort_values("fold")
    stored = json.load(open(os.path.join(ROOT, PUBLISHED[objective])))[layer]["best_mcc"]
    rep, fix, nes = (g[c].to_numpy() for c in
                     ("reported_MCC", "fixed_strict_MCC", "nested_MCC"))
    complete = len(g) == len(BENCH[layer]["folds"][objective])

    def paired(a, b):
        d = a - b
        if np.allclose(d, 0):
            return None
        try:
            return float(wilcoxon(a, b).pvalue)
        except Exception:
            return None

    o = oof[(oof.objective == objective) & (oof.layer == layer)]
    s = dict(
        outer_folds=int(len(g)), complete=bool(complete),
        stored_reported_MCC=float(stored),
        reported_MCC_mean=float(rep.mean()), reported_MCC_sd=float(rep.std()),
        replication_error=float(rep.mean() - stored) if complete else None,
        fixed_strict_MCC_mean=float(fix.mean()), fixed_strict_MCC_sd=float(fix.std()),
        nested_MCC_mean=float(nes.mean()), nested_MCC_sd=float(nes.std()),
        nested_MCC_pooled=mcc_at_half(o.true_label.to_numpy(), o.pred_nested.to_numpy()),
        reported_MCC_pooled=mcc_at_half(o.true_label.to_numpy(), o.pred_reported.to_numpy()),
        inner_best_MCC_mean=float(g.inner_best_MCC.mean()),
        optimism_reported_minus_nested=float(rep.mean() - nes.mean()),
        vocabulary_effect_reported_minus_fixed_strict=float(rep.mean() - fix.mean()),
        selection_effect_fixed_strict_minus_nested=float(fix.mean() - nes.mean()),
        folds_where_nested_below_reported=int((nes < rep).sum()),
        wilcoxon_p_reported_vs_nested=paired(rep, nes),
        wilcoxon_p_reported_vs_fixed_strict=paired(rep, fix),
        selected_model_counts=dict(Counter(g.selected_model)),
        selected_blocks_counts=dict(Counter(g.selected_blocks)),
        folds_selecting_esm=int(g.selected_use_esm.astype(bool).sum()),
        n_trials=N_TRIALS, n_inner=N_INNER, seconds=float(g.seconds.sum()))
    summary[f"{objective}/{layer}"] = s
    print(f"\n  {objective} / {layer}   ({len(g)} outer folds"
          f"{'' if complete else ' - INCOMPLETE'})")
    print(f"    reported (stored)            {stored:.4f}")
    print(f"    reported (reproduced here)   {s['reported_MCC_mean']:.4f} +/- "
          f"{s['reported_MCC_sd']:.3f}")
    print(f"    fixed config, strict vocab   {s['fixed_strict_MCC_mean']:.4f} +/- "
          f"{s['fixed_strict_MCC_sd']:.3f}")
    print(f"    NESTED                       {s['nested_MCC_mean']:.4f} +/- "
          f"{s['nested_MCC_sd']:.3f}    (pooled {s['nested_MCC_pooled']:.4f})")
    print(f"    optimism (reported - nested) {s['optimism_reported_minus_nested']:+.4f}   "
          f"nested below reported in {s['folds_where_nested_below_reported']}/{len(g)} folds   "
          f"Wilcoxon p = {s['wilcoxon_p_reported_vs_nested']}")
    print(f"    selected: {s['selected_model_counts']}   ESM chosen in "
          f"{s['folds_selecting_esm']}/{len(g)} folds")

summary["_meta"] = dict(
    script="scripts/48_nested_cv.py", seed=SEED, n_trials=N_TRIALS, n_inner=N_INNER,
    sampler="optuna TPESampler(seed=0)", sd="population (ddof=0)",
    threads_per_classifier=N_JOBS,
    python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
    scipy=scipy.__version__, scikit_learn=sklearn.__version__,
    lightgbm=lightgbm.__version__, xgboost=xgboost.__version__, optuna=optuna.__version__,
    wall_seconds_this_run=round(time.time() - T_START, 1),
    scope="training data only; no held-out file is read and nothing is re-locked")

df.to_csv(os.path.join(RES, f"nested_cv{TAG}.csv"), index=False)
oof.to_csv(os.path.join(RES, f"nested_cv_oof{TAG}.csv"), index=False)
json.dump(summary, open(os.path.join(RES, f"nested_cv_summary{TAG}.json"), "w"), indent=2)
print(f"\n[saved] results/nested_cv{TAG}.csv, results/nested_cv_oof{TAG}.csv, "
      f"results/nested_cv_summary{TAG}.json")
