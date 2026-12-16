"""Tests for the MLP model and its sweep loop (small, fast settings)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("torch")
import mlp  # noqa: E402
import train_mlp  # noqa: E402

FAST = dict(batch_size=32, max_epochs=400, patience=40)


def _smooth(n=240, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, 3)) * [1, 10, 1e6]  # very different scales on purpose
    y = 1 + X[:, 0] + 0.5 * (X[:, 1] / 10) ** 2 + 0.3 * X[:, 2] / 1e6
    return X, y


def test_build_mlp_shape():
    net = mlp.build_mlp(5, width=16, depth=3)
    assert sum(isinstance(m, mlp.nn.Linear) for m in net) == 4  # 3 hidden + output


def test_mlp_fits_smooth_function_with_early_stopping():
    X, y = _smooth()
    m = mlp.MLPRegressor(width=32, depth=2, lr=3e-3, weight_decay=0.0, **FAST)
    res = m.fit(X[:160], y[:160], X[160:200], y[160:200])
    assert 1 <= res.best_epoch <= res.stopped_epoch <= FAST["max_epochs"]
    assert res.best_val_loss == pytest.approx(min(res.history))
    assert np.abs(m.predict(X[200:]) - y[200:]).mean() < 0.05


def test_fixed_epochs_and_reproducibility():
    X, y = _smooth()
    a = mlp.MLPRegressor(width=16, depth=2, lr=1e-3, weight_decay=1e-5, seed=7, **FAST)
    b = mlp.MLPRegressor(width=16, depth=2, lr=1e-3, weight_decay=1e-5, seed=7, **FAST)
    ra, rb = a.fit(X, y, epochs=20), b.fit(X, y, epochs=20)
    assert ra.best_epoch == ra.stopped_epoch == 20
    assert np.array_equal(a.predict(X), b.predict(X))


def test_fit_needs_exactly_one_stopping_rule():
    X, y = _smooth(40)
    m = mlp.MLPRegressor(width=8, depth=1, lr=1e-3, weight_decay=0.0, **FAST)
    with pytest.raises(ValueError):
        m.fit(X, y)
    with pytest.raises(ValueError):
        m.fit(X, y, X, y, epochs=5)


def test_sweep_and_evaluate_log_target_and_refit():
    X, y = _smooth(300, seed=1)
    y = np.exp(0.3 * y)  # positive, Cd-like
    d = {"X_tr": X[:180], "y_tr": y[:180], "X_va": X[180:240], "y_va": y[180:240],
         "X_te": X[240:], "y_te": y[240:]}
    grid = {"width": [8, 32], "depth": [2], "lr": [3e-3], "weight_decay": [0.0]}
    res = train_mlp.sweep_and_evaluate(grid, FAST, d, "cd", "log", refit=True)
    assert len(res["sweep"]) == 2
    best_val = min(r["val"]["mean_rel"] for r in res["sweep"])
    assert res["val"]["mean_rel"] == best_val
    assert res["test"]["mean_rel"] < 0.05
    assert len(res["pred_te"]) == 60 and (res["pred_te"] > 0).all()


def test_cosine_schedule_runs_fixed_epochs_and_ends_at_zero_lr():
    X, y = _smooth()
    m = mlp.MLPRegressor(width=16, depth=2, lr=3e-3, weight_decay=0.0, schedule="cosine", epochs=60, batch_size=32)
    res = m.fit(X[:160], y[:160], X[160:200], y[160:200])  # validation only monitored
    assert res.best_epoch == res.stopped_epoch == 60 and len(res.history) == 60
    assert res.best_val_loss == res.history[-1]  # final weights, not the best epoch
    assert m.optimizer_.param_groups[0]["lr"] == pytest.approx(0.0, abs=1e-12)


def test_cosine_schedule_requires_epochs():
    X, y = _smooth(40)
    with pytest.raises(ValueError):
        mlp.MLPRegressor(width=8, depth=1, lr=1e-3, weight_decay=0.0, schedule="cosine").fit(X, y, X, y)


def test_cosine_refit_is_less_seed_sensitive_than_constant():
    """Retraining for a fixed number of epochs: cosine decay should make seeds agree more."""
    X, y = _smooth(300, seed=5)
    def spread(schedule):
        ps = []
        for s in range(3):
            m = mlp.MLPRegressor(width=32, depth=2, lr=1e-2, weight_decay=0.0, schedule=schedule, batch_size=32, seed=s)
            m.fit(X[:240], y[:240], epochs=150)
            ps.append(m.predict(X[240:]))
        return float(np.std(ps, axis=0).mean())
    assert spread("cosine") < spread("constant")


def test_sweep_with_cosine_epochs_in_grid():
    X, y = _smooth(300, seed=1)
    d = {"X_tr": X[:180], "y_tr": y[:180], "X_va": X[180:240], "y_va": y[180:240],
         "X_te": X[240:], "y_te": y[240:]}
    grid = {"width": [16], "depth": [2], "lr": [3e-3], "weight_decay": [0.0], "epochs": [20, 80]}
    res = train_mlp.sweep_and_evaluate(grid, {"batch_size": 32, "schedule": "cosine"}, d, "cl", "none")
    assert res["best_epoch"] == res["params"]["epochs"]
    assert {r["best_epoch"] for r in res["sweep"]} == {20, 80}
