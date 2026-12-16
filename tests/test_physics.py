"""Tests for the physics priors and residual targets."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from physics import TRANSFORMS, add_physics_priors, prior_values, zero_lift_angle_deg  # noqa: E402


@pytest.mark.parametrize("params, expected", [([2, 4], -2.077), ([4, 4], -4.155), ([0, 0], 0.0), ([3, 0], 0.0)])
def test_zero_lift_angle_textbook(params, expected):
    # NACA 2412: thin-airfoil theory gives -2.08 deg (Anderson); P = 0 means no camber at all.
    assert zero_lift_angle_deg(params) == pytest.approx(expected, abs=2e-3)


def test_five_digit_zero_lift_angle():
    assert zero_lift_angle_deg([2, 3, 0]) == pytest.approx(-1.09, abs=0.01)  # NACA 23012


@pytest.mark.parametrize("name", list(TRANSFORMS))
def test_transforms_round_trip(name):
    y, p = np.array([0.01, 0.02, 0.05]), np.array([0.007, 0.008, 0.009])
    fwd, inv = TRANSFORMS[name]
    assert np.allclose(inv(fwd(y, p), p), y)


def _rows():
    return pd.DataFrame({"naca_family": [4, 4], "naca4_m": [0.0, 2.0], "naca4_p": [0.0, 4.0],
                         "naca5_l": [np.nan] * 2, "naca5_p": [np.nan] * 2, "naca5_q": [np.nan] * 2,
                         "alpha_deg": [5.0, 0.0], "reynolds": [1e6, 3.2e6]})


def test_add_physics_priors_values():
    d = add_physics_priors(_rows())
    assert d.cl_thin[0] == pytest.approx(2 * np.pi * np.radians(5))
    assert d.cl_thin_camber[0] == pytest.approx(d.cl_thin[0])  # symmetric: no camber term
    assert d.cl_thin_camber[1] == pytest.approx(2 * np.pi * np.radians(2.077), abs=1e-3)
    assert d.cd_flat_plate[0] == pytest.approx(2 * 0.074 / 1e6 ** 0.2)


def test_prior_values_defaults_to_ones():
    d = add_physics_priors(_rows())
    assert np.all(prior_values(d, {"name": "cl"}) == 1)
    assert np.allclose(prior_values(d, {"prior": "cd_flat_plate"}), d.cd_flat_plate)


def test_residual_target_in_baseline_and_mlp():
    """If the truth is exactly the prior plus a linear term, a linear residual model is exact."""
    import train_baselines

    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(120, 2))
    p = np.sin(3 * X[:, 0])  # wiggly prior a linear model alone could not fit
    y = p + 0.3 * X[:, 1]
    data = {"X_tr": X[:80], "y_tr": y[:80], "p_tr": p[:80], "X_va": X[80:100], "y_va": y[80:100], "p_va": p[80:100],
            "X_te": X[100:], "y_te": y[100:], "p_te": p[100:]}
    grid = {"degree": [1], "alpha": [1e-8]}
    res = train_baselines.select_and_evaluate("poly_ridge", grid, data, "cl", "minus_prior")
    assert res["test"]["mae"] < 1e-6
    direct = train_baselines.select_and_evaluate("poly_ridge", grid, data, "cl", "none")
    assert direct["test"]["mae"] > 0.05
