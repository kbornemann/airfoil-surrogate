"""Resample surface Cp to fixed chordwise stations, and integrate it back to lift.

Each airfoil's surface (ordered TE -> upper -> LE -> lower, see extract.py) is split at the
leading edge (minimum x). Cp and y are interpolated linearly in x at the same cosine-spaced
stations on both surfaces, which bunch points near the leading and trailing edges:

    x_k = (1 - cos(pi * k / (n - 1))) / 2,   k = 0 .. n-1   (x_0 = 0, x_{n-1} = 1)

The model target for one airfoil is the vector [Cp_upper(x_0..x_{n-1}), Cp_lower(x_0..x_{n-1})].
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from extract import integrate_cp


def cosine_stations(n: int) -> np.ndarray:
    return (1.0 - np.cos(np.pi * np.arange(n) / (n - 1))) / 2.0


def _monotone_in_x(part: np.ndarray) -> np.ndarray:
    """Sort a surface branch by x (LE -> TE) and drop duplicate x so np.interp is well defined."""
    part = part[np.argsort(part[:, 0], kind="stable")]
    _, keep = np.unique(part[:, 0], return_index=True)
    return part[np.sort(keep)]


def resample_surface(xyc: np.ndarray, n: int) -> dict[str, np.ndarray]:
    """Interpolate y and Cp of both surfaces at ``n`` cosine stations in x.

    Stations are scaled to the airfoil's own [x_min, x_max] so both ends hit real nodes.
    Returns x, y_upper, y_lower, cp_upper, cp_lower (each of length n).
    """
    le = int(np.argmin(xyc[:, 0]))
    upper = _monotone_in_x(xyc[: le + 1])
    lower = _monotone_in_x(xyc[le:])
    x0, x1 = xyc[:, 0].min(), xyc[:, 0].max()
    x = x0 + (x1 - x0) * cosine_stations(n)
    return {
        "x": x,
        "y_upper": np.interp(x, upper[:, 0], upper[:, 1]),
        "y_lower": np.interp(x, lower[:, 0], lower[:, 1]),
        "cp_upper": np.interp(x, upper[:, 0], upper[:, 2]),
        "cp_lower": np.interp(x, lower[:, 0], lower[:, 2]),
    }


def build_cp_dataset(names, surfaces, n: int) -> dict[str, np.ndarray]:
    """Stack resampled surfaces: cp (N, 2n), x (N, n), y_upper / y_lower (N, n), in ``names`` order."""
    rs = [resample_surface(surfaces[name], n) for name in names]
    return {
        "cp": np.stack([np.concatenate([r["cp_upper"], r["cp_lower"]]) for r in rs]),
        "x": np.stack([r["x"] for r in rs]),
        "y_upper": np.stack([r["y_upper"] for r in rs]),
        "y_lower": np.stack([r["y_lower"] for r in rs]),
    }


def loop_from_resampled(x, y_upper, y_lower, cp):
    """Closed counter-clockwise loop (TE -> upper -> LE -> lower) for one resampled airfoil."""
    n = len(x)
    cp_u, cp_l = cp[:n], cp[n:]
    lx = np.concatenate([x[::-1], x[1:-1]])
    ly = np.concatenate([y_upper[::-1], y_lower[1:-1]])
    lc = np.concatenate([cp_u[::-1], cp_l[1:-1]])
    return lx, ly, lc


def cl_from_cp(ds: dict[str, np.ndarray], cp: np.ndarray, alpha_deg: np.ndarray) -> np.ndarray:
    """Pressure lift coefficient of every airfoil from (predicted or true) resampled Cp."""
    out = np.empty(len(cp))
    for i in range(len(cp)):
        lx, ly, lc = loop_from_resampled(ds["x"][i], ds["y_upper"][i], ds["y_lower"][i], cp[i])
        out[i] = integrate_cp(lx, ly, lc, float(alpha_deg[i]))[0]
    return out


def cp_metrics(cp_true: np.ndarray, cp_pred: np.ndarray, cl_true: np.ndarray, cl_pred: np.ndarray) -> dict:
    """Pointwise and per-airfoil Cp errors, plus the error of lift integrated from predicted Cp."""
    err = np.abs(cp_pred - cp_true)
    per_airfoil_max = err.max(axis=1)
    cl_err = np.abs(cl_pred - cl_true)
    return {
        "cp_mae": float(err.mean()),
        "cp_p95_point": float(np.percentile(err, 95)),
        "cp_max_err_median": float(np.median(per_airfoil_max)),
        "cp_max_err_p95": float(np.percentile(per_airfoil_max, 95)),
        "cl_from_cp_mae": float(cl_err.mean()),
        "cl_from_cp_p95": float(np.percentile(cl_err, 95)),
    }


def resampling_check(df: pd.DataFrame, surfaces, n: int) -> pd.Series:
    """|Cl_p from resampled true Cp - Cl_p from airfrans| per airfoil: the error resampling alone adds."""
    ds = build_cp_dataset(df["name"], surfaces, n)
    cl_rs = cl_from_cp(ds, ds["cp"], df["alpha_deg"].to_numpy())
    return pd.Series(np.abs(cl_rs - df["cl_pressure"].to_numpy()), index=df["name"])
