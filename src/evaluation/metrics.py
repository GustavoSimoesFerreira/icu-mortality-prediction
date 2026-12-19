"""
Evaluation metrics and a subgroup fairness audit.

We deliberately report more than accuracy: medical outcomes are imbalanced, so
AUPRC and calibration matter, and performance should be checked per subgroup.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)


def compute_metrics(y_true, y_prob, threshold: float = 0.5) -> dict:
    """Return the headline metrics for a set of predicted probabilities."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    recall = tp / (tp + fn) if (tp + fn) else 0.0        # sensitivity
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0

    return {
        "auroc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "auprc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "recall": round(float(recall), 4),
        "specificity": round(float(specificity), 4),
        "precision": round(float(precision), 4),
        "predicted_positive_rate": round(float(y_pred.mean()), 4),
        **calibration_intercept_slope(y_true, y_prob),
    }


def calibration_intercept_slope(y_true, y_prob, eps: float = 1e-6) -> dict:
    """Calibration-in-the-large (ideal 0) and calibration slope (ideal 1)."""
    y = np.asarray(y_true)
    p = np.clip(np.asarray(y_prob, dtype=float), eps, 1 - eps)
    lp = np.log(p / (1 - p))
    slope = sm.Logit(y, sm.add_constant(lp)).fit(disp=0).params[1]
    citl = sm.GLM(
        y, np.ones_like(lp), family=sm.families.Binomial(), offset=lp
    ).fit().params[0]
    return {"cal_intercept": round(float(citl), 3), "cal_slope": round(float(slope), 3)}


def bootstrap_ci(y_true, p_a, p_b=None, metric=roc_auc_score, n=1000, seed=42) -> dict:
    """Percentile bootstrap 95% CI for a metric (and for A - B if p_b is given)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true)
    p_a = np.asarray(p_a)
    p_b = None if p_b is None else np.asarray(p_b)
    stats, diffs = [], []
    while len(stats) < n:
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():  # resample has one class only
            continue
        a = metric(y[idx], p_a[idx])
        stats.append(a)
        if p_b is not None:
            diffs.append(a - metric(y[idx], p_b[idx]))
    out = {
        "estimate": round(float(metric(y, p_a)), 4),
        "ci95": [round(float(v), 4) for v in np.percentile(stats, [2.5, 97.5])],
    }
    if p_b is not None:
        out["diff_vs_b"] = round(float(metric(y, p_a) - metric(y, p_b)), 4)
        out["diff_ci95"] = [round(float(v), 4) for v in np.percentile(diffs, [2.5, 97.5])]
    return out


def fairness_by_group(
    y_true, y_prob, groups: pd.DataFrame, group_columns, min_events: int = 10
) -> pd.DataFrame:
    """AUROC (with bootstrap CI) and observed event rate per subgroup.

    AUROC is only reported when a subgroup has at least `min_events` events AND
    `min_events` non-events; below that the estimate is too unstable to compare.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    rows = []

    for col in group_columns:
        if col not in groups.columns:
            continue
        values = groups[col].astype("object").fillna("Unknown")
        for val, mask in values.groupby(values).groups.items():
            idx = groups.index.get_indexer(mask)
            yt, yp = y_true[idx], y_prob[idx]
            n_events = int(yt.sum())
            enough = n_events >= min_events and (len(yt) - n_events) >= min_events
            row = {
                "attribute": col,
                "group": str(val),
                "n": len(idx),
                "n_events": n_events,
                "observed_rate": round(float(yt.mean()), 4),
                "auroc": None,
                "auroc_ci95": None,
                "note": "" if enough else f"fewer than {min_events} events or non-events",
            }
            if enough:
                ci = bootstrap_ci(yt, yp, n=500)
                row["auroc"], row["auroc_ci95"] = ci["estimate"], ci["ci95"]
            rows.append(row)

    return pd.DataFrame(rows)
