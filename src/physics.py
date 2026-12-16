"""Simple physics formulas used as baselines ("priors") for residual models.

A residual model learns only the part the formula gets wrong:
  lift:  target = Cl - Cl_prior                 prediction = model + Cl_prior
  drag:  target = log(Cd / Cd_prior)            prediction = exp(model) * Cd_prior

Priors (added as columns by ``add_physics_priors``):
  cl_thin         2*pi*alpha                    thin-airfoil theory, ignoring camber
  cl_thin_camber  2*pi*(alpha - alpha_L0)       thin-airfoil theory with each airfoil's zero-lift angle
  cd_flat_plate   2 * 0.074 / Re^0.2            turbulent skin friction on both sides of a flat plate
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# (forward, inverse) target transforms; ``p`` is the prior (ignored by the non-residual ones).
TRANSFORMS = {
    "none": (lambda y, p: y, lambda z, p: z),
    "log": (lambda y, p: np.log(y), lambda z, p: np.exp(z)),
    "minus_prior": (lambda y, p: y - p, lambda z, p: z + p),
    "log_ratio": (lambda y, p: np.log(y / p), lambda z, p: np.exp(z) * p),
}


def naca_params(row) -> list[float]:
    if row.naca_family == 4:
        return [row.naca4_m, row.naca4_p]
    return [row.naca5_l, row.naca5_p, row.naca5_q]


def zero_lift_angle_deg(params, n: int = 4000) -> float:
    """Thin-airfoil zero-lift angle: alpha_L0 = -(1/pi) * integral_0^pi dz/dx (cos(t) - 1) dt.

    The camber line z(x) is the NACA one; x = (1 - cos t) / 2. Midpoint rule in t.
    """
    from airfrans.naca_generator import camber_line

    t = (np.arange(n) + 0.5) * np.pi / n
    x = (1 - np.cos(t)) / 2
    z = camber_line(np.asarray(params, dtype=float), x)[0]
    dzdx = np.gradient(z, x)
    return float(-np.degrees(np.sum(dzdx * (np.cos(t) - 1)) / n))


def add_physics_priors(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with alpha_l0_deg, cl_thin, cl_thin_camber and cd_flat_plate columns."""
    out = df.copy()
    cache: dict[tuple, float] = {}
    a0 = []
    for r in out.itertuples(index=False):
        key = tuple(naca_params(r))
        if key not in cache:
            cache[key] = zero_lift_angle_deg(key)
        a0.append(cache[key])
    out["alpha_l0_deg"] = a0
    out["cl_thin"] = 2 * np.pi * np.radians(out["alpha_deg"])
    out["cl_thin_camber"] = 2 * np.pi * np.radians(out["alpha_deg"] - out["alpha_l0_deg"])
    out["cd_flat_plate"] = 2 * 0.074 / out["reynolds"] ** 0.2
    return out


def prior_values(frame: pd.DataFrame, target: dict) -> np.ndarray:
    """The prior column named by a target config, or ones when the target has none."""
    prior = target.get("prior")
    return frame[prior].to_numpy(float) if prior else np.ones(len(frame))
