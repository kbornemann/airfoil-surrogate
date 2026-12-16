"""Turn the AirfRANS dataset into a tabular dataset for surrogate modelling.

Reads every simulation listed in the dataset's ``manifest.json`` and writes:

  <out>/scalars.csv   one row per simulation: inputs (NACA parameters, U_inf, alpha, Re),
                      force coefficients from the airfrans package, a Cp-integration
                      cross-check, and one boolean column per official split.
  <out>/surface.npz   the airfoil surface for every simulation, ordered
                      trailing edge -> upper surface -> leading edge -> lower surface,
                      with x, y and Cp at each mesh node. Stored ragged:
                      simulation i is x[offsets[i]:offsets[i+1]] (same for y, cp).

Deliberately makes NO modelling choices: no resampling of the surface, no
normalization, no validation split. Those belong in later, configurable steps.

Usage:
    python src/extract.py --root data/AirfRANS/Dataset --out data/processed
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

CHORD = 1.0  # AirfRANS airfoils have unit chord with the leading edge at the origin.


# ---------------------------------------------------------------------------
# Pure helpers (no airfrans / file I/O), unit-tested directly.
# ---------------------------------------------------------------------------

def parse_name(name: str) -> dict:
    """Decode a simulation name such as ``airFoil2D_SST_U_alpha_<NACA params>``.

    4-digit series: 3 params (M, P, XX). 5-digit series: 4 params (L, P, Q, XX).
    The params are continuous (AirfRANS samples them), not integer digits.
    """
    tokens = name.split("_")
    u_inf, alpha_deg = float(tokens[2]), float(tokens[3])
    params = [float(t) for t in tokens[4:]]
    row = {
        "u_inf": u_inf,
        "alpha_deg": alpha_deg,
        "naca_family": np.nan,
        "naca4_m": np.nan, "naca4_p": np.nan,
        "naca5_l": np.nan, "naca5_p": np.nan, "naca5_q": np.nan,
        "thickness": np.nan,
    }
    if len(params) == 3:
        row.update(naca_family=4, naca4_m=params[0], naca4_p=params[1], thickness=params[2])
    elif len(params) == 4:
        row.update(naca_family=5, naca5_l=params[0], naca5_p=params[1],
                   naca5_q=params[2], thickness=params[3])
    else:
        raise ValueError(f"Cannot parse NACA parameters from simulation name {name!r}")
    return row


def order_surface_loop(lines: np.ndarray, xy: np.ndarray) -> np.ndarray:
    """Order surface nodes into one closed loop starting at the trailing edge.

    Args:
        lines: (n_segments, 2) node indices of each surface segment.
        xy: (n_nodes, 2) node coordinates.

    Returns indices so that xy[order] runs TE -> upper surface -> LE -> lower
    surface (counter-clockwise), without repeating the start node.
    """
    n = xy.shape[0]
    neighbours: list[list[int]] = [[] for _ in range(n)]
    for a, b in lines:
        neighbours[a].append(b)
        neighbours[b].append(a)
    if any(len(nb) != 2 for nb in neighbours):
        bad = sum(len(nb) != 2 for nb in neighbours)
        raise ValueError(f"Surface is not a single closed loop ({bad} nodes without exactly 2 neighbours)")

    start = int(np.argmax(xy[:, 0]))
    order = [start, neighbours[start][0]]
    while len(order) < n:
        prev, cur = order[-2], order[-1]
        nb = neighbours[cur]
        nxt = nb[0] if nb[0] != prev else nb[1]
        if nxt == start:
            raise ValueError("Surface has more than one loop")
        order.append(nxt)
    order = np.asarray(order)

    # Shoelace signed area: positive means counter-clockwise = upper surface first.
    x, y = xy[order, 0], xy[order, 1]
    if np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y) < 0:
        order = np.concatenate([order[:1], order[1:][::-1]])
    return order


def integrate_cp(x: np.ndarray, y: np.ndarray, cp: np.ndarray, alpha_deg: float) -> tuple[float, float]:
    """Pressure lift and drag coefficients from a closed, counter-clockwise Cp loop.

    Trapezoidal rule on each straight segment. Only the PRESSURE contribution:
    skin friction is not in Cp, so this cannot recover the viscous drag.
    """
    dx = np.roll(x, -1) - x
    dy = np.roll(y, -1) - y
    cp_mid = 0.5 * (cp + np.roll(cp, -1))
    # Force / (q_inf * chord) = -sum(Cp * n_out * ds), with n_out * ds = (dy, -dx) for CCW.
    fx = -np.sum(cp_mid * dy) / CHORD
    fy = np.sum(cp_mid * dx) / CHORD
    a = np.deg2rad(alpha_deg)
    cl_p = -fx * np.sin(a) + fy * np.cos(a)
    cd_p = fx * np.cos(a) + fy * np.sin(a)
    return float(cl_p), float(cd_p)


# ---------------------------------------------------------------------------
# Per-simulation extraction.
# ---------------------------------------------------------------------------

def process_one(root: str, name: str) -> tuple[dict, np.ndarray]:
    """Load one simulation and return (scalar row, surface array of shape (n, 3): x, y, Cp)."""
    from airfrans import Simulation
    from airfrans.reorganize import reorganize

    sim = Simulation(root=root, name=name)
    row = {"name": name, **parse_name(name)}
    row["reynolds"] = float(sim.inlet_velocity * CHORD / sim.NU)

    (cd, cd_p, cd_v), (cl, cl_p, cl_v) = sim.force_coefficient()
    row.update(cl=float(cl), cl_pressure=float(cl_p), cl_viscous=float(cl_v),
               cd=float(cd), cd_pressure=float(cd_p), cd_viscous=float(cd_v))

    # Surface pressure, mapped onto the airfoil patch exactly as airfrans does in force().
    xy = sim.airfoil_position
    p = reorganize(sim.position[sim.surface], xy, sim.pressure[sim.surface]).ravel()
    lines = np.asarray(sim.airfoil.lines).reshape(-1, 3)[:, 1:]
    order = order_surface_loop(lines, xy)
    x, y = xy[order, 0], xy[order, 1]
    cp = p[order] / (0.5 * float(sim.inlet_velocity) ** 2)  # p in AirfRANS is p/rho

    cl_p_check, cd_p_check = integrate_cp(x, y, cp, row["alpha_deg"])
    row.update(n_surface_nodes=len(order),
               cl_pressure_from_cp=cl_p_check, cd_pressure_from_cp=cd_p_check)
    return row, np.stack([x, y, cp], axis=1)


def _process_star(args: tuple[str, str]) -> tuple[dict, np.ndarray]:
    return process_one(*args)


def extract(root: Path, out: Path, workers: int, limit: int | None = None) -> pd.DataFrame:
    with open(root / "manifest.json") as f:
        manifest: dict[str, list[str]] = json.load(f)
    names = sorted({n for split in manifest.values() for n in split})
    if limit is not None:
        names = names[:limit]

    jobs = [(str(root), n) for n in names]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(tqdm(pool.map(_process_star, jobs, chunksize=4), total=len(jobs), desc="Extracting"))
    else:
        results = [_process_star(j) for j in tqdm(jobs, desc="Extracting")]

    rows, surfaces = zip(*results)
    df = pd.DataFrame(rows)
    for split, members in manifest.items():
        df[split] = df["name"].isin(set(members))

    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "scalars.csv", index=False)
    offsets = np.concatenate([[0], np.cumsum([s.shape[0] for s in surfaces])])
    stacked = np.concatenate(surfaces, axis=0)
    np.savez_compressed(out / "surface.npz", names=df["name"].to_numpy(dtype=str), offsets=offsets,
                        x=stacked[:, 0], y=stacked[:, 1], cp=stacked[:, 2])
    return df


def report(df: pd.DataFrame) -> None:
    """Print a short sanity summary of the extracted table."""
    split_cols = [c for c in df.columns if c.endswith(("_train", "_test"))]
    print(f"\n{len(df)} simulations "
          f"({(df.naca_family == 4).sum()} NACA 4-digit, {(df.naca_family == 5).sum()} NACA 5-digit)")
    for c in split_cols:
        print(f"  {c:16s} {int(df[c].sum()):5d}")
    for col in ["reynolds", "alpha_deg", "cl", "cd"]:
        print(f"  {col:10s} min {df[col].min():.4g}  max {df[col].max():.4g}")
    diff = (df.cl_pressure - df.cl_pressure_from_cp).abs()
    print(f"  Cp-integration check |cl_p(airfrans) - cl_p(Cp)|: median {diff.median():.2e}, max {diff.max():.2e}")
    print("  (small but nonzero is expected: airfrans uses averaged point normals, this uses segment geometry)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="AirfRANS Dataset folder (contains manifest.json)")
    ap.add_argument("--out", type=Path, required=True, help="Output folder")
    ap.add_argument("--workers", type=int, default=4, help="Parallel processes (each holds one mesh in memory)")
    ap.add_argument("--limit", type=int, default=None, help="Only process the first N simulations (smoke test)")
    args = ap.parse_args()
    df = extract(args.root, args.out, args.workers, args.limit)
    report(df)


if __name__ == "__main__":
    main()
