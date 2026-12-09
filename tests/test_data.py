"""Tests for src/data.py, on a synthetic table shaped like scalars.csv."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import data  # noqa: E402


@pytest.fixture
def df() -> pd.DataFrame:
    """200 sims. 'full': 160 train / 40 test, 'scarce': 50 train, 'reynolds'/'aoa': middle band trains."""
    rng = np.random.default_rng(42)
    n = 200
    out = pd.DataFrame({
        "name": [f"sim{i:03d}" for i in range(n)],
        "reynolds": rng.uniform(2e6, 6e6, n),
        "alpha_deg": rng.uniform(-5, 15, n),
        "cl": rng.normal(size=n),
    })
    full_test = np.zeros(n, bool)
    full_test[rng.choice(n, 40, replace=False)] = True
    out["full_train"], out["full_test"] = ~full_test, full_test
    scarce = np.zeros(n, bool)
    scarce[np.flatnonzero(~full_test)[:50]] = True
    out["scarce_train"] = scarce
    re_in = out.reynolds.between(3e6, 5e6)
    out["reynolds_train"], out["reynolds_test"] = re_in, ~re_in
    a_in = out.alpha_deg.between(-2.5, 12.5)
    out["aoa_train"], out["aoa_test"] = a_in, ~a_in
    return out


@pytest.mark.parametrize("task", data.TASKS)
def test_random_split_partitions_official_train(df, task):
    s = data.make_split(df, task)
    pool = set(df.loc[df[f"{task}_train"], "name"])
    assert set(s.train) | set(s.val) == pool
    assert not set(s.train) & set(s.val)
    assert len(s.val) == round(data.VAL_FRACTION * len(pool))
    test_col = "full_test" if task == "scarce" else f"{task}_test"
    assert set(s.test) == set(df.loc[df[test_col], "name"])
    assert not (set(s.train) | set(s.val)) & set(s.test)


def test_random_split_is_deterministic_per_seed(df):
    assert data.make_split(df, "full", seed=1) == data.make_split(df, "full", seed=1)
    assert data.make_split(df, "full", seed=1).val != data.make_split(df, "full", seed=2).val


@pytest.mark.parametrize("task,col", [("reynolds", "reynolds"), ("aoa", "alpha_deg")])
def test_edge_split_takes_both_extremes(df, task, col):
    s = data.make_split(df, task, val_strategy="edge")
    train, val, _ = s.frames(df)
    lo, hi = val[col] < train[col].min(), val[col] > train[col].max()
    assert (lo | hi).all()  # every val sim lies outside the remaining train range
    assert abs(lo.sum() - hi.sum()) <= 1  # split evenly between the low and high end


def test_edge_split_rejected_for_interpolation_tasks(df):
    with pytest.raises(ValueError):
        data.make_split(df, "full", val_strategy="edge")


def test_bad_arguments(df):
    with pytest.raises(ValueError):
        data.make_split(df, "nope")
    with pytest.raises(ValueError):
        data.make_split(df, "full", val_fraction=0.0)
    with pytest.raises(ValueError):
        data.make_split(df, "full", val_strategy="stratified")


def test_overlapping_official_splits_detected(df):
    df.loc[0, ["full_train", "full_test"]] = True
    with pytest.raises(ValueError):
        data.make_split(df, "full")


def test_frames_returns_rows_in_split_order(df):
    s = data.make_split(df, "full")
    train, val, test = s.frames(df)
    assert list(train["name"]) == list(s.train) and list(test["name"]) == list(s.test)


def test_standardizer_roundtrip_and_train_only_fit():
    rng = np.random.default_rng(0)
    train = rng.normal(5.0, 2.0, size=(100, 3))
    train[:, 2] = 7.0  # constant column
    sc = data.Standardizer().fit(train)
    z = sc.transform(train)
    assert np.allclose(z[:, :2].mean(0), 0) and np.allclose(z[:, :2].std(0), 1)
    assert np.allclose(z[:, 2], 0)
    other = rng.normal(size=(10, 3))
    assert np.allclose(sc.inverse_transform(sc.transform(other)), other)
    with pytest.raises(ValueError):
        data.Standardizer().fit(np.array([[1.0], [np.nan]]))
    with pytest.raises(RuntimeError):
        data.Standardizer().transform(train)


def test_surface_data_roundtrip(tmp_path):
    a, b = np.arange(12.0).reshape(4, 3), -np.arange(9.0).reshape(3, 3)
    stacked = np.concatenate([a, b])
    np.savez(tmp_path / "surface.npz", names=np.array(["s0", "s1"]), offsets=np.array([0, 4, 7]),
             x=stacked[:, 0], y=stacked[:, 1], cp=stacked[:, 2])
    surf = data.SurfaceData.from_dir(tmp_path)
    assert len(surf) == 2 and "s1" in surf
    assert np.array_equal(surf["s0"], a) and np.array_equal(surf["s1"], b)
