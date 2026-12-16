"""Tests for geometric features, metrics, model factories and the baseline tuning loop."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data  # noqa: E402
import evaluate  # noqa: E402
import models  # noqa: E402
import train_baselines  # noqa: E402


def _row(**kw):
    base = dict(naca_family=4, naca4_m=np.nan, naca4_p=np.nan, naca5_l=np.nan, naca5_p=np.nan, naca5_q=np.nan)
    return pd.Series({**base, **kw})


def test_camber_stats_naca2412():
    mc, pos = data.camber_stats(_row(naca4_m=2.0, naca4_p=4.0))
    assert mc == pytest.approx(0.02, abs=1e-6) and pos == pytest.approx(0.4, abs=1e-3)


def test_camber_stats_p_zero_is_symmetric():
    assert data.camber_stats(_row(naca4_m=6.9, naca4_p=0.0)) == (0.0, 0.0)


def test_camber_stats_naca230_family():
    # NACA 230xx: design Cl 0.3, max camber at 15% chord.
    mc, pos = data.camber_stats(_row(naca_family=5, naca5_l=2.0, naca5_p=3.0, naca5_q=0.0))
    assert pos == pytest.approx(0.15, abs=0.01) and 0.015 < mc < 0.02


def test_regression_metrics_known_values():
    m = evaluate.regression_metrics(np.array([1.0, 2.0, 4.0]), np.array([1.5, 2.0, 3.0]))
    assert m["mae"] == pytest.approx(0.5)
    assert m["mean_rel"] == pytest.approx((0.5 + 0 + 0.25) / 3)
    assert m["spearman"] == pytest.approx(1.0)


def test_expand_grid():
    assert models.expand_grid({"a": [1, 2], "b": [3]}) == [{"a": 1, "b": 3}, {"a": 2, "b": 3}]


@pytest.mark.parametrize("family,params", [
    ("poly_ridge", {"degree": 2, "alpha": 1e-6}),
    ("gp", {"kernel": "rbf"}), ("gp", {"kernel": "matern52"}),
    ("gp_capped", {"kernel": "rbf", "variance_cap": 10}), ("gp_linear", {"kernel": "matern52"}),
    ("gbt", {"learning_rate": 0.1, "max_leaf_nodes": 15}),
])
def test_models_fit_a_smooth_function(family, params):
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(300, 3)) * [1, 10, 1e6]  # wildly different scales on purpose
    y = 1 + X[:, 0] + 0.5 * (X[:, 1] / 10) ** 2
    m = models.make_model(family, params, n_features=3).fit(X[:250], y[:250])
    assert np.abs(m.predict(X[250:]) - y[250:]).mean() < 0.1


def test_select_and_evaluate_picks_lowest_val_error():
    rng = np.random.default_rng(1)
    X = rng.uniform(-1, 1, size=(200, 2))
    y = 2 + X[:, 0] ** 2 + X[:, 1]  # quadratic, so degree 2 must beat degree 1
    d = {"X_tr": X[:120], "y_tr": y[:120], "X_va": X[120:160], "y_va": y[120:160],
         "X_te": X[160:], "y_te": y[160:]}
    res = train_baselines.select_and_evaluate("poly_ridge", {"degree": [1, 2], "alpha": [1e-6]}, d, "cd", "none")
    assert res["params"]["degree"] == 2
    assert res["test"]["mae"] < 1e-3
    assert len(res["selection"]) == 2 and len(res["pred_te"]) == 40


def test_log_transform_predicts_in_original_units():
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 1, size=(150, 1))
    y = np.exp(1 + 2 * X[:, 0])
    d = {"X_tr": X[:100], "y_tr": y[:100], "X_va": X[100:125], "y_va": y[100:125],
         "X_te": X[125:], "y_te": y[125:]}
    res = train_baselines.select_and_evaluate("poly_ridge", {"degree": [1], "alpha": [1e-8]}, d, "cd", "log")
    assert res["test"]["mean_rel"] < 1e-6  # log-linear target is exact in log space


def test_gp_variance_cap_is_respected():
    rng = np.random.default_rng(3)
    X = rng.uniform(-1, 1, size=(80, 2))
    y = X[:, 0] ** 3 + X[:, 1]
    m = models.make_model("gp_capped", {"kernel": "rbf", "variance_cap": 1}, n_features=2).fit(X, y)
    assert m[-1].kernel_.k1.k1.constant_value <= 1 + 1e-9


def test_gp_linear_falls_back_to_linear_trend_far_away():
    rng = np.random.default_rng(4)
    X = rng.uniform(0, 1, size=(60, 1))
    y = 3 * X[:, 0] + 0.05 * np.sin(12 * X[:, 0])
    m = models.make_model("gp_linear", {"kernel": "rbf"}, n_features=1).fit(X, y)
    assert m.predict(np.array([[5.0]]))[0] == pytest.approx(15.0, rel=0.02)
