"""Tests for the separation detector and extrapolation distances."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from failure_modes import signed_beyond  # noqa: E402
from separation import reversed_fraction  # noqa: E402


def _loop(n=201):
    """Symmetric 12% loop, TE -> upper -> LE -> lower, with x cosine-spaced."""
    t = np.linspace(0, np.pi, n)
    x = (1 + np.cos(t)) / 2  # 1 -> 0
    yt = 0.6 * (0.2969 * np.sqrt(x) - 0.126 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    return np.r_[x, x[::-1][1:]], np.r_[yt, -yt[::-1][1:]]


def test_attached_flow_has_no_reversed_shear():
    x, y = _loop()
    tau = np.column_stack([np.ones_like(x), np.zeros_like(x)])  # all shear points downstream
    assert reversed_fraction(x, y, tau) == (0.0, 0.0)


def test_reversed_region_length_is_measured():
    x, y = _loop(2001)
    tau = np.column_stack([np.ones_like(x), np.zeros_like(x)])
    upper = np.arange(len(x)) <= np.argmin(x)
    tau[upper & (x > 0.7), 0] = -1.0  # backflow over the last 30% of the upper surface
    up, lo = reversed_fraction(x, y, tau)
    assert up == pytest.approx(0.30, abs=0.01)
    assert lo == 0.0


def test_leading_edge_region_is_ignored():
    x, y = _loop()
    tau = np.column_stack([np.where(x < 0.03, -1.0, 1.0), np.zeros_like(x)])
    assert reversed_fraction(x, y, tau) == (0.0, 0.0)


def test_signed_beyond():
    v = np.array([2.0, 3.0, 4.0, 5.0, 6.5])
    assert np.allclose(signed_beyond(v, 3.0, 5.0), [-1.0, 0.0, 0.0, 0.0, 1.5])
