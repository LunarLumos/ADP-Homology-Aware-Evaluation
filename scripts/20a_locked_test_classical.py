"""Locked evaluation, stage A - non-neural predictions on the independent test set.

Split out from the original single script because PyTorch and LightGBM each ship
their own libomp; loading both in one process on macOS first segfaults and, once
the import order is fixed, deadlocks inside LightGBM's OpenMP fork. This stage
therefore imports NO torch. Stage B does the neural model, stage C does all
metrics and statistics.

Produces raw predicted probabilities only. Nothing is selected or tuned here —
every model was fixed by artifacts/locked_config.json before this ran.
"""
import os, sys, json, pickle, time, warnings
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import descriptors as ds
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

SEED = 0
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
LOCK = json.load(open(os.path.join(ROOT, "artifacts/locked_config.json")))

# the model select_lock chose, per layer
SELECTED = {"layer1": lambda: RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1),
            "layer2": lambda: XGBClassifier(n_estimators=250, max_depth=5, learning_rate=0.08,
                                            subsample=0.9, colsample_bytree=0.8, n_jobs=-1,
                                            random_state=SEED, eval_metric="logloss", verbosity=0)}

OUTP = {}
for layer in ("layer1", "layer2"):
    B = BENCH[layer]
    tr_seq, y_tr = B["train_seq"], B["y_train"]
    te_seq, y_te = B["ind_seq"], B["y_ind"]
    t0 = time.time()
    print(f"\n{'='*100}\n{layer.upper()} stage A   train {len(y_tr)}  test {len(y_te)} "
          f"(pos {int(y_te.sum())})   selected: {LOCK[layer]['model_name']}\n{'='*100}", flush=True)

    dtr, _ = ds.build(tr_seq)
    dte, _ = ds.build(te_seq)
    k3tr, vocab = ds.kmer(tr_seq, 3, top=400)          # vocabulary from TRAINING only
    k3te, _ = ds.kmer(te_seq, 3, vocab=vocab)
    dtr["KMER3"], dte["KMER3"] = k3tr, k3te
    keys = ("AAC", "DPC", "KMER3", "CTD", "PseAAC", "PhysChem")
    Xtr = np.hstack([dtr[k] for k in keys])
    Xte = np.hstack([dte[k] for k in keys])
    # the selected model is the length-residualised variant
    Ltr, Lte = ds.length(tr_seq), ds.length(te_seq)
    # length residualisation: coefficients are fitted on TRAINING ONLY and the
    # same coefficients are applied to the test set. Fitting them separately puts
    # the two sets in different feature spaces.
    _beta = ds.fit_length_residualiser(np.hstack([dtr[k] for k in keys[:-1]]), Ltr)
    Xtr_nl = ds.apply_length_residualiser(np.hstack([dtr[k] for k in keys[:-1]]), Ltr, _beta)
    Xte_nl = ds.apply_length_residualiser(np.hstack([dte[k] for k in keys[:-1]]), Lte, _beta)
    print(f"  descriptors built ({time.time()-t0:.0f}s)  ALL={Xtr.shape[1]}D  ALL_noLen={Xtr_nl.shape[1]}D",
          flush=True)

    preds = {}

    m = RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1).fit(Ltr, y_tr)
    preds["Length-only RF"] = m.predict_proba(Lte)[:, 1]
    print("  length-only done", flush=True)

    Mx = B["M_cross"]
    pos = Mx[y_tr == 1].max(axis=0)
    neg = Mx[y_tr == 0].max(axis=0)
    preds["HomologyLookup"] = (pos - neg + 1) / 2
    print("  homology lookup done", flush=True)

    m = SELECTED[layer]().fit(Xtr_nl, y_tr)
    preds["Selected classical (ALL_noLen)"] = m.predict_proba(Xte_nl)[:, 1]
    print("  selected classical done", flush=True)

    m = LGBMClassifier(n_estimators=400, learning_rate=0.08, num_leaves=31,
                       random_state=SEED, n_jobs=-1, verbose=-1).fit(Xtr, y_tr)
    preds["Classical (all desc., LGBM)"] = m.predict_proba(Xte)[:, 1]
    print("  classical LGBM done", flush=True)


    OUTP[layer] = dict(preds=preds, y=y_te, nn=B["nn_ident_ind"],
                       seqs=te_seq, ids=B["ind_ids"])

pickle.dump(OUTP, open(os.path.join(ROOT, "artifacts/test_preds_classical.pkl"), "wb"))
print(f"\n[saved] artifacts/test_preds_classical.pkl  "
      f"({sum(len(v['preds']) for v in OUTP.values())} prediction vectors)")
