"""Offline tests for evaluation metrics (no data needed)."""

import numpy as np
import pandas as pd

from src.evaluation.metrics import (
    bootstrap_ci,
    calibration_intercept_slope,
    fairness_by_group,
)


def test_bootstrap_ci_contains_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.4 + rng.random(300) * 0.6, 0, 1)
    r = bootstrap_ci(y, p, n=200)
    assert r["ci95"][0] <= r["estimate"] <= r["ci95"][1]


def test_calibration_perfect_model():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 5000)
    y = rng.binomial(1, p)
    cal = calibration_intercept_slope(y, p)
    assert abs(cal["cal_intercept"]) < 0.15
    assert abs(cal["cal_slope"] - 1) < 0.15


def test_fairness_skips_auroc_with_few_events():
    y = np.array([1] + [0] * 49 + [1] * 25 + [0] * 25)
    p = np.linspace(0, 1, 100)
    groups = pd.DataFrame({"g": ["small"] * 50 + ["big"] * 50})
    out = fairness_by_group(y, p, groups, ["g"]).set_index("group")
    assert out.loc["small", "n_events"] == 1
    assert pd.isna(out.loc["small", "auroc"])
    assert out.loc["big", "auroc"] is not None
