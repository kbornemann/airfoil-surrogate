"""Tests for Cp resampling, integration back to lift, multi-output MLP and the Cp sweep."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from airfrans.naca_generator import naca_generator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import cp  # noqa: E402
from extract import integrate_cp  # noqa: E402

ALPHA = 4.0


def _airfoil(n=200):
    """NACA 2412 loop TE -> upper -> LE -> lower with a smooth made-up Cp = -2y + x."""
    xy = naca_generator([2.0, 4.0, 12.0], nb_samples=n, verbose=False)[:-1]
    return np.column_stack([xy, -2 * xy[:, 1] + xy[:, 0]])


def test_cosine_stations_endpoints_and_clustering():
    x = cp.cosine_stations(128)
    assert x[0] == 0 and x[-1] == pytest.approx(1)
    assert np.all(np.diff(x) > 0)
    assert x[1] - x[0] < (x[64] - x[63]) / 50  # much finer at the leading edge


def test_resample_recovers_linear_field_and_geometry():
    xyc = _airfoil()
    r = cp.resample_surface(xyc, 64)
    assert np.allclose(r["cp_upper"], -2 * r["y_upper"] + r["x"], atol=1e-12)
    assert (r["y_upper"] >= r["y_lower"] - 1e-12).all()


def test_cl_from_resampled_cp_matches_full_resolution():
    xyc = _airfoil(400)
    full = integrate_cp(xyc[:, 0], xyc[:, 1], xyc[:, 2], ALPHA)[0]
    ds = cp.build_cp_dataset(["a"], {"a": xyc}, 128)
    assert cp.cl_from_cp(ds, ds["cp"], np.array([ALPHA]))[0] == pytest.approx(full, rel=1e-3)


def test_cp_metrics_known_values():
    t = np.zeros((2, 4)); p = np.array([[0.1, 0, 0, 0], [0, 0, 0.3, 0]])
    m = cp.cp_metrics(t, p, np.array([1.0, 2.0]), np.array([1.1, 2.0]))
    assert m["cp_mae"] == pytest.approx(0.05)
    assert m["cp_max_err_median"] == pytest.approx(0.2)
    assert m["cl_from_cp_mae"] == pytest.approx(0.05)


def test_global_scaling_keeps_one_scale():
    torch = pytest.importorskip("torch")  # noqa: F841
    from mlp import GlobalStandardizer
    Y = np.column_stack([np.linspace(0, 10, 50), np.linspace(0, 1, 50)])
    s = GlobalStandardizer().fit(Y)
    assert s.scale_[0] == s.scale_[1]
    assert np.allclose(s.inverse_transform(s.transform(Y)), Y)


def test_multi_output_mlp_and_sweep():
    pytest.importorskip("torch")
    import train_cp
    rng = np.random.default_rng(0)
    X = rng.uniform(-1, 1, size=(160, 2))
    xs = np.linspace(0, 1, 6)
    Y = X[:, :1] * xs + X[:, 1:] ** 2  # 6 smooth outputs
    xyc = _airfoil(60)
    ds1 = cp.build_cp_dataset(["a"], {"a": xyc}, 3)  # geometry for the Cl check (2 x 3 = 6 outputs)
    def ds(k):
        return {key: np.repeat(v, k, axis=0) for key, v in ds1.items()}
    d = {"X_tr": X[:100], "Y_tr": Y[:100], "X_va": X[100:130], "Y_va": Y[100:130], "X_te": X[130:], "Y_te": Y[130:],
         "ds_va": ds(30), "ds_te": ds(30), "alpha_va": np.full(30, ALPHA), "alpha_te": np.full(30, ALPHA)}
    grid = {"width": [16, 64], "depth": [2], "lr": [3e-3], "weight_decay": [0.0], "epochs": [150]}
    res = train_cp.sweep_and_evaluate(grid, {"batch_size": 32, "schedule": "cosine", "y_scaling": "global"}, d)
    assert res["pred_te"].shape == (30, 6)
    assert res["test"]["cp_mae"] < 0.05
    assert len(res["sweep"]) == 2 and np.isfinite(res["test"]["cl_from_cp_mae"])
