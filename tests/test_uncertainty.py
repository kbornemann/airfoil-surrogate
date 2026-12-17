"""Tests for uncertainty metrics, GP std output and the MLP ensemble."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import uncertainty as U  # noqa: E402
from models import make_model  # noqa: E402

LEVELS = [0.5, 0.8, 0.9, 0.95]


def _gaussian(n=200_000, scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    sigma = rng.uniform(0.5, 2.0, n)
    return sigma * rng.standard_normal(n), np.zeros(n), sigma * scale


def test_calibrated_gaussian_gives_nominal_coverage():
    z, mu, sigma = _gaussian()
    m = U.uncertainty_metrics(z, mu, sigma, LEVELS)
    for lv in LEVELS:
        assert m[f"coverage_{int(100 * lv)}"] == pytest.approx(lv, abs=0.005)
    assert m["z_std"] == pytest.approx(1.0, abs=0.01)
    assert m["spearman_err_sigma"] > 0.2  # bigger sigma -> bigger errors


def test_overconfident_sigmas_undercover():
    z, mu, sigma = _gaussian(scale=0.5)  # claimed sigma half the real one
    m = U.uncertainty_metrics(z, mu, sigma, LEVELS)
    assert m["coverage_90"] < 0.65
    assert m["z_std"] == pytest.approx(2.0, abs=0.02)


def test_calibration_curve_shape():
    z, mu, sigma = _gaussian(n=20_000)
    c = U.calibration_curve(z, mu, sigma)
    assert len(c) == len(U.CURVE_LEVELS)
    assert np.allclose(c.observed, c.expected, atol=0.02)


@pytest.mark.parametrize("family, params", [("gp", {"kernel": "rbf"}), ("gp_capped", {"kernel": "rbf", "variance_cap": 10}),
                                            ("gp_linear", {"kernel": "rbf"})])
def test_gp_std_grows_away_from_data(family, params):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, size=(60, 2))
    y = np.sin(3 * X[:, 0]) + X[:, 1]
    mu, sigma, _ = U.gp_predict(family, params, X, y, np.array([[0.5, 0.5], [3.0, 3.0]]))
    assert mu.shape == sigma.shape == (2,)
    assert sigma[1] > 5 * sigma[0]


def test_gp_linear_mean_unchanged_by_return_std():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, size=(40, 2)); y = X @ [1.0, -2.0] + 0.1 * np.sin(5 * X[:, 0])
    m = make_model("gp_linear", {"kernel": "rbf"}, n_features=2).fit(X, y)
    assert np.allclose(m.predict(X[:5]), m.predict(X[:5], return_std=True)[0])


def test_mlp_ensemble_members_differ_and_average():
    pytest.importorskip("torch")
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(100, 2)); z = X[:, 0] ** 2 + X[:, 1]
    params = {"width": 16, "depth": 2, "lr": 3e-3, "weight_decay": 0.0, "epochs": 50}
    mu, sd, members, _ = U.mlp_ensemble(params, {"batch_size": 32, "schedule": "cosine"}, X, z, X[:10], seeds=[0, 1, 2])
    assert members.shape == (3, 10)
    assert np.allclose(mu, members.mean(0)) and (sd > 0).all()


def test_nll_scale_fixes_overconfidence():
    z, mu, sigma = _gaussian(scale=0.5)
    s = U.nll_scale(z, mu, sigma)
    assert s == pytest.approx(2.0, rel=0.01)
    m = U.uncertainty_metrics(z, mu, s * sigma, LEVELS)
    assert m["coverage_90"] == pytest.approx(0.90, abs=0.01)
