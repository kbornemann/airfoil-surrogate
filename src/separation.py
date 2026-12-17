"""Detect separated flow from the wall shear stress of the raw AirfRANS fields.

Attached boundary-layer flow drags the wall downstream, so the wall shear stress points towards
the trailing edge (+x). Where it points back towards the leading edge, the near-wall flow runs
backwards: the boundary layer has separated.

For each surface we report the fraction of chord, over x/c in [X_MIN, 1], where the tangential
wall shear points upstream. The first 5% of chord is skipped because the stagnation point and the
flow around the leading edge legitimately run "backwards" there. A case counts as separated when
the reversed region is longer than MIN_FRACTION of the chord on either surface (shorter reversed
patches are treated as noise).
"""
from __future__ import annotations

import numpy as np

from extract import order_surface_loop

X_MIN = 0.05
MIN_FRACTION = 0.01  # set 2026-12-17: reversed shear over < 1% of chord is treated as noise


def _surface_parts(x: np.ndarray) -> tuple[slice, slice]:
    """Loop runs TE -> upper -> LE -> lower; split at the leading edge (minimum x)."""
    le = int(np.argmin(x))
    return slice(0, le + 1), slice(le, len(x))


def reversed_fraction(x: np.ndarray, y: np.ndarray, tau: np.ndarray, x_min: float = X_MIN) -> tuple[float, float]:
    """Chord fraction with upstream-pointing wall shear on (upper, lower), for an ordered loop.

    ``x, y``: loop coordinates (TE -> upper -> LE -> lower), chord 1; ``tau``: (n, 2) wall shear.
    """
    out = []
    for part in _surface_parts(x):
        xs, ys, ts = x[part], y[part], tau[part]
        order = np.argsort(xs)
        xs, ys, ts = xs[order], ys[order], ts[order]
        tangent = np.gradient(np.column_stack([xs, ys]), axis=0)  # points towards the TE (+x)
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
        shear = np.sum(ts * tangent, axis=1)
        dx = np.gradient(xs)  # chord length each node stands for
        keep = xs >= x_min
        out.append(float(np.sum(dx[keep & (shear < 0)])))
    return out[0], out[1]


def separation_one(root: str, name: str) -> dict:
    """Load one simulation and measure reversed wall shear on both surfaces."""
    from airfrans import Simulation

    sim = Simulation(root=root, name=name)
    xy = sim.airfoil_position
    tau = np.asarray(sim.wallshearstress(over_airfoil=True))[:, :2]
    lines = np.asarray(sim.airfoil.lines).reshape(-1, 3)[:, 1:]
    order = order_surface_loop(lines, xy)
    up, lo = reversed_fraction(xy[order, 0], xy[order, 1], tau[order])
    return {"name": name, "reversed_upper": up, "reversed_lower": lo,
            "separated": bool(max(up, lo) > MIN_FRACTION)}
