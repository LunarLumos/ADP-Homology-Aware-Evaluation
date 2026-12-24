"""Phase 15 - statistical machinery shared by the evaluation scripts.

Distinguishes three things the manuscript must not conflate:
  a higher score, a statistically significant improvement, and a
  scientifically meaningful improvement (effect size vs a stated threshold).
"""
import numpy as np
from scipy import stats
from sklearn.metrics import (matthews_corrcoef, accuracy_score, roc_auc_score,
                             average_precision_score, f1_score, recall_score,
                             balanced_accuracy_score, precision_score,
                             brier_score_loss)

METRIC_ORDER = ["MCC", "ACC", "BACC", "Precision", "Sn", "Sp", "F1", "AUC", "PRAUC", "Brier"]


def all_metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    two = len(set(y.tolist())) > 1
    return dict(
        MCC=matthews_corrcoef(y, yh),
        ACC=accuracy_score(y, yh),
        BACC=balanced_accuracy_score(y, yh),
        Precision=precision_score(y, yh, zero_division=0),
        Sn=recall_score(y, yh, pos_label=1, zero_division=0),
        Sp=recall_score(y, yh, pos_label=0, zero_division=0),
        F1=f1_score(y, yh, zero_division=0),
        AUC=roc_auc_score(y, p) if two else np.nan,
        PRAUC=average_precision_score(y, p) if two else np.nan,
        Brier=brier_score_loss(y, p))


def bootstrap_ci(y, p, fn, n_boot=2000, alpha=0.05, seed=0, stratified=True):
    """Percentile bootstrap CI for any metric function fn(y, p)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    idx_pos, idx_neg = np.where(y == 1)[0], np.where(y == 0)[0]
    vals = []
    for _ in range(n_boot):
        if stratified:
            b = np.concatenate([rng.choice(idx_pos, len(idx_pos), replace=True),
                                rng.choice(idx_neg, len(idx_neg), replace=True)])
        else:
            b = rng.integers(0, n, n)
        if len(set(y[b].tolist())) < 2:
            continue
        try:
            vals.append(fn(y[b], p[b]))
        except Exception:
            continue
    vals = np.array(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return (np.nan, np.nan, np.nan)
    return (float(np.mean(vals)),
            float(np.percentile(vals, 100 * alpha / 2)),
            float(np.percentile(vals, 100 * (1 - alpha / 2))))


def paired_bootstrap_diff(y, p_a, p_b, fn, n_boot=2000, alpha=0.05, seed=0):
    """Paired bootstrap on the SAME resampled indices; returns delta CI and p-value.

    p-value is the two-sided proportion of resamples in which the sign of the
    difference is reversed (a bootstrap achieved significance level)."""
    rng = np.random.default_rng(seed)
    idx_pos, idx_neg = np.where(y == 1)[0], np.where(y == 0)[0]
    d = []
    for _ in range(n_boot):
        b = np.concatenate([rng.choice(idx_pos, len(idx_pos), replace=True),
                            rng.choice(idx_neg, len(idx_neg), replace=True)])
        if len(set(y[b].tolist())) < 2:
            continue
        try:
            d.append(fn(y[b], p_a[b]) - fn(y[b], p_b[b]))
        except Exception:
            continue
    d = np.array(d, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return dict(delta=np.nan, lo=np.nan, hi=np.nan, p=np.nan)
    obs = fn(y, p_a) - fn(y, p_b)
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return dict(delta=float(obs), lo=float(np.percentile(d, 100 * alpha / 2)),
                hi=float(np.percentile(d, 100 * (1 - alpha / 2))), p=float(min(p, 1.0)))


def paired_fold_test(a, b):
    """Compare two models across matched CV folds.

    Reports the paired t-test, the Wilcoxon signed-rank test (no normality
    assumption, appropriate for 10 folds), and Cohen's d_z."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    d = a - b
    out = dict(n=len(d), mean_a=float(a.mean()), mean_b=float(b.mean()),
               delta=float(d.mean()), sd_delta=float(d.std(ddof=1)) if len(d) > 1 else np.nan)
    if len(d) > 1 and d.std() > 0:
        out["t_p"] = float(stats.ttest_rel(a, b).pvalue)
        try:
            out["wilcoxon_p"] = float(stats.wilcoxon(a, b).pvalue)
        except Exception:
            out["wilcoxon_p"] = np.nan
        out["cohen_dz"] = float(d.mean() / d.std(ddof=1))
    else:
        out["t_p"] = out["wilcoxon_p"] = out["cohen_dz"] = np.nan
    return out


def holm_bonferroni(pvals, alpha=0.05):
    """Holm-Bonferroni step-down adjustment. Returns adjusted p-values."""
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    adj = np.empty(n)
    running = 0.0
    for rank, i in enumerate(order):
        val = (n - rank) * p[i]
        running = max(running, val)
        adj[i] = min(running, 1.0)
    return adj


def delong_auc_test(y, p_a, p_b):
    """DeLong's test for two correlated ROC AUCs."""
    y = np.asarray(y)
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    m, n = len(pos), len(neg)

    def structural(p):
        X, Y = p[pos], p[neg]
        # midrank-based placement values
        v01 = np.array([(np.sum(Y < x) + 0.5 * np.sum(Y == x)) / n for x in X])
        v10 = np.array([(np.sum(X > y_) + 0.5 * np.sum(X == y_)) / m for y_ in Y])
        auc = v01.mean()
        return auc, v01, v10

    a1, v01a, v10a = structural(p_a)
    a2, v01b, v10b = structural(p_b)
    S01 = np.cov(np.vstack([v01a, v01b]))
    S10 = np.cov(np.vstack([v10a, v10b]))
    S = S01 / m + S10 / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    if var <= 0:
        return dict(auc_a=a1, auc_b=a2, delta=a1 - a2, z=np.nan, p=np.nan)
    z = (a1 - a2) / np.sqrt(var)
    return dict(auc_a=float(a1), auc_b=float(a2), delta=float(a1 - a2),
                z=float(z), p=float(2 * stats.norm.sf(abs(z))))


def wilson(k, n, alpha=0.05):
    if n == 0:
        return (np.nan, np.nan)
    z = stats.norm.ppf(1 - alpha / 2)
    p = k / n
    d = 1 + z ** 2 / n
    c = p + z ** 2 / (2 * n)
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2))
    return ((c - h) / d, (c + h) / d)


def prior_corrected_threshold(p_train_pos, p_test_pos, thr=0.5):
    """Threshold that keeps the decision rule calibrated when the class prior
    changes between training and deployment (train 0.50 -> test 0.228 here).

    Derived from the standard prior-shift correction to the posterior odds."""
    r = (p_test_pos / (1 - p_test_pos)) / (p_train_pos / (1 - p_train_pos))
    o = thr / (1 - thr)
    o_new = o / r
    return o_new / (1 + o_new)
