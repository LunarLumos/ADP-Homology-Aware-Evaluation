"""Phase 3 - layer-2 class imbalance.

Layer 2 is 500 T1D : 200 T2D and its weak point is specificity (T2D recall),
not sensitivity. Three interventions are compared:

  1. scale_pos_weight sweep          (0.25 ... 4.0, plus the balanced value)
  2. focal loss                      (custom gradient/Hessian, gamma sweep)
  3. decision-threshold selection    (0.30 ... 0.80 in 0.01 steps)

Everything is chosen by NESTED cross-validation: an inner cluster-grouped loop
picks the weight / gamma / threshold, an outer loop reports. A hyperparameter
never sees the fold it is scored on, so the reported number is not optimistic.

The analytically prior-corrected threshold already in place is NOT modified. It
remains the default reported operating point; the swept threshold is reported
alongside it as an alternative.

Layer 1 is included as a control -- it is balanced, so these interventions
should do little there, and if they appear to help it is a warning sign.

TRAINING DATA ONLY.
"""
import os, sys, json, pickle, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT
import descriptors as ds
import stats as S
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import matthews_corrcoef, recall_score, roc_auc_score
from lightgbm import LGBMClassifier

SEED = 0
PRIMARY = "greedy0.7"
BENCH = pickle.load(open(os.path.join(ROOT, "artifacts/benchmark.pkl"), "rb"))
P1 = json.load(open(os.path.join(ROOT, "artifacts/phase1_best.json")))
WEIGHTS = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]
GAMMAS = [0.0, 0.5, 1.0, 2.0, 3.0]
THRESHOLDS = np.round(np.arange(0.30, 0.801, 0.01), 2)


def focal_obj(gamma, alpha=0.5):
    """Binary focal loss gradient and Hessian for LightGBM's custom objective.

    With p = sigmoid(z) and p_t = p for positives, 1-p for negatives,
        FL = -a_t (1 - p_t)^gamma log(p_t)
    Differentiating and using dp_t/dz = (2y-1) p_t (1 - p_t) gives

        dFL/dz = (2y-1) a_t (1 - p_t)^gamma [gamma p_t log(p_t) + p_t - 1]

    The (2y-1) factor is +1 for positives and -1 for negatives. An earlier
    version had these reversed, which trained the model to MAXIMISE the loss and
    produced AUC ~0.10 (systematically anti-predictive) rather than a null
    result. The Hessian uses the plain logistic form p_t(1-p_t), which is
    positive definite and stable; the exact focal Hessian can go negative and
    destabilise boosting.
    """
    def f(y_true, y_pred):
        p = 1.0 / (1.0 + np.exp(-np.clip(y_pred, -30, 30)))
        y = y_true
        pt = np.where(y == 1, p, 1.0 - p)
        at = np.where(y == 1, alpha, 1.0 - alpha)
        pt = np.clip(pt, 1e-9, 1 - 1e-9)
        bracket = gamma * pt * np.log(pt) + pt - 1.0
        grad = (2.0 * y - 1.0) * at * (1.0 - pt) ** gamma * bracket
        hess = np.maximum(at * (1.0 - pt) ** gamma * pt * (1.0 - pt), 1e-6)
        return grad, hess
    return f


def build_X(layer, seqs):
    cfg = P1[layer]
    parts = []
    for b in cfg["blocks"]:
        if b == "AAC":
            parts.append(ds.aac(seqs))
        elif b == "DPC":
            parts.append(ds.dpc(seqs))
        elif b == "KMER3":
            parts.append(ds.kmer(seqs, 3, top=400)[0])
        elif b == "CTD":
            parts.append(ds.ctd(seqs))
        elif b == "PseAAC":
            parts.append(ds.pseaac(seqs))
        elif b == "PhysChem":
            parts.append(ds.physchem(seqs))
        elif b == "LENGTH":
            parts.append(ds.length(seqs))
        elif b == "BIOPHYS":
            parts.append(ds.biophys(seqs))
    return np.hstack(parts).astype(np.float32)


def lgbm(spw=1.0, gamma=None):
    kw = dict(n_estimators=400, num_leaves=31, learning_rate=0.06,
              min_child_samples=10, reg_lambda=1.0, n_jobs=-1,
              random_state=SEED, verbose=-1)
    if gamma is None:
        return LGBMClassifier(scale_pos_weight=spw, **kw)
    return LGBMClassifier(objective=focal_obj(gamma), **kw)


def prob(model, X):
    """Positive-class probability, robust to LightGBM's custom-objective output.

    With a built-in objective predict_proba returns an (n, 2) matrix. With a
    custom objective (focal loss here) it returns a 1-D array of RAW scores that
    must be passed through a sigmoid. Assuming the 2-D shape crashes the
    focal-loss arm, so both shapes are handled explicitly.
    """
    p = np.asarray(model.predict_proba(X))
    if p.ndim == 2:
        p = p[:, 1]
    if not np.all((p >= 0) & (p <= 1)):
        p = 1.0 / (1.0 + np.exp(-p))
    return p


rows = []
summary = {}
for layer in ("layer2", "layer1"):
    B = BENCH[layer]
    seqs, y = B["train_seq"], B["y_train"]
    X = build_X(layer, seqs)
    groups = B["clusters_train"][("greedy", 0.7)]
    outer = B["folds"][PRIMARY]
    bal = float((y == 0).sum() / max((y == 1).sum(), 1))
    print(f"\n{'='*104}\n{layer}: n={len(y)} pos={int(y.sum())} neg={int((1-y).sum())}  "
          f"balanced scale_pos_weight={bal:.3f}   X={X.shape}\n"
          f"  nested CV: {len(outer)} outer folds, inner cluster-grouped selection"
          f"\n{'='*104}", flush=True)

    picked_w, picked_g, picked_t = [], [], []
    oof = dict(base=np.zeros(len(y)), w=np.zeros(len(y)), f=np.zeros(len(y)))
    thr_outer = np.zeros(len(y))

    for oi, (tr, te) in enumerate(outer):
        tr, te = np.array(tr), np.array(te)
        g_tr = groups[tr]
        k = min(5, len(set(g_tr.tolist())))
        inner = list(StratifiedGroupKFold(k, shuffle=True, random_state=SEED)
                     .split(X[tr], y[tr], groups=g_tr)) if k >= 3 else []
        inner = [(a, b) for a, b in inner if len(set(y[tr][b].tolist())) == 2]

        # --- inner selection of scale_pos_weight ---
        best_w, best_ws = 1.0, -2
        for w in WEIGHTS:
            sc = []
            for a, b in inner:
                m = lgbm(spw=w).fit(X[tr][a], y[tr][a])
                sc.append(matthews_corrcoef(y[tr][b], (prob(m, X[tr][b]) >= .5).astype(int)))
            if sc and np.mean(sc) > best_ws:
                best_w, best_ws = w, float(np.mean(sc))
        picked_w.append(best_w)

        # --- inner selection of focal gamma ---
        best_g, best_gs = 0.0, -2
        for gmm in GAMMAS:
            sc = []
            for a, b in inner:
                m = lgbm(gamma=gmm).fit(X[tr][a], y[tr][a])
                sc.append(matthews_corrcoef(y[tr][b], (prob(m, X[tr][b]) >= .5).astype(int)))
            if sc and np.mean(sc) > best_gs:
                best_g, best_gs = gmm, float(np.mean(sc))
        picked_g.append(best_g)

        # --- inner selection of the decision threshold, using the base model ---
        inner_p, inner_y = [], []
        for a, b in inner:
            m = lgbm().fit(X[tr][a], y[tr][a])
            inner_p.append(prob(m, X[tr][b])); inner_y.append(y[tr][b])
        if inner_p:
            ip, iy = np.concatenate(inner_p), np.concatenate(inner_y)
            best_t = max(THRESHOLDS,
                         key=lambda t: matthews_corrcoef(iy, (ip >= t).astype(int)))
        else:
            best_t = 0.5
        picked_t.append(float(best_t))

        # --- outer scoring with the inner-selected settings ---
        oof["base"][te] = prob(lgbm().fit(X[tr], y[tr]), X[te])
        oof["w"][te] = prob(lgbm(spw=best_w).fit(X[tr], y[tr]), X[te])
        oof["f"][te] = prob(lgbm(gamma=best_g).fit(X[tr], y[tr]), X[te])
        thr_outer[te] = best_t
        print(f"    outer fold {oi+1:2d}: inner picked w={best_w:<4} gamma={best_g:<4} "
              f"thr={best_t:.2f}", flush=True)

    def rep(name, p, thr):
        yh = (p >= thr).astype(int) if np.isscalar(thr) else (p >= thr).astype(int)
        m = matthews_corrcoef(y, yh)
        sn = recall_score(y, yh, pos_label=1, zero_division=0)
        sp = recall_score(y, yh, pos_label=0, zero_division=0)
        a = roc_auc_score(y, p)
        print(f"    {name:34s} MCC {m:.4f}  Sn {sn:.3f}  Sp {sp:.3f}  AUC {a:.4f}")
        rows.append(dict(layer=layer, method=name, MCC=m, Sn=sn, Sp=sp, AUC=a))
        return m

    print()
    base = rep("baseline (unweighted, thr 0.5)", oof["base"], 0.5)
    wm = rep("scale_pos_weight (nested)", oof["w"], 0.5)
    fm = rep("focal loss (nested gamma)", oof["f"], 0.5)
    tm = rep("nested per-fold threshold", oof["base"], thr_outer)
    bestw_t = rep("weighted + nested threshold", oof["w"], thr_outer)

    print(f"\n    inner selections: weights {sorted(set(picked_w))}  "
          f"gammas {sorted(set(picked_g))}  thresholds "
          f"{np.min(picked_t):.2f}-{np.max(picked_t):.2f} (median {np.median(picked_t):.2f})")
    best = max([("baseline", base), ("weighted", wm), ("focal", fm),
                ("threshold", tm), ("weighted+threshold", bestw_t)], key=lambda t: t[1])
    print(f"    -> best: {best[0]} at MCC {best[1]:.4f} ({best[1]-base:+.4f} vs baseline)")
    summary[layer] = dict(baseline=float(base), weighted=float(wm), focal=float(fm),
                          threshold=float(tm), weighted_threshold=float(bestw_t),
                          best_method=best[0], best_mcc=float(best[1]),
                          gain=float(best[1] - base),
                          median_threshold=float(np.median(picked_t)),
                          weights_picked=sorted(set(picked_w)),
                          gammas_picked=sorted(set(picked_g)))

pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results/phase3_imbalance.csv"), index=False)
json.dump(summary, open(os.path.join(ROOT, "artifacts/phase3_imbalance.json"), "w"), indent=2)
print(f"\n[saved] results/phase3_imbalance.csv and artifacts/phase3_imbalance.json")
