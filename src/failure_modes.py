"""Extrapolation and failure-mode analysis for four representative models.

Usage:
    python src/failure_modes.py --data data/processed --raw data/AirfRANS/Dataset --out results/failure_modes

Models (residual targets, agreed 2026-12-17): poly ridge, GP + linear and boosted trees from
results/residual_baselines, and the 5-member MLP ensemble mean from results/uncertainty.

For every test case of every run:
  error         |dCl| for lift, |dCd| / Cd for drag
  fail          error above the fixed limits (lift 0.03, drag 10%)
  beyond        signed distance outside the training range of the extrapolated variable
                (reynolds task: Re in millions; aoa task: alpha in degrees; negative = below range)
  nn_dist       distance to the nearest training case in the 5 inputs, standardized on the
                training set (catches gaps inside the range too)
  p_share       pressure share of drag; p_share > 0.5 flags "possibly separated"
Wall-shear separation check (separation.py) on: every flagged case, every case any model fails,
and 50 random other cases for comparison.

Writes cases.csv, separation.csv and failure_counts.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from data import add_geometric_features, load_scalars, make_split

MODELS = {"poly_ridge": "results/residual_baselines", "gp_linear": "results/residual_baselines",
          "gbt": "results/residual_baselines", "mlp_ensemble": "results/uncertainty"}
TARGETS = {"cl_res_camber": "lift", "log_cd_res_fp": "drag"}
LIMITS = {"lift": 0.03, "drag": 0.10}  # agreed 2026-12-17
P_SHARE_FLAG = 0.5                      # agreed 2026-12-17
N_REFERENCE = 50
EXTRAPOLATED = {"reynolds": ("reynolds", 1e6), "aoa": ("alpha_deg", 1.0)}  # column, unit


def load_predictions() -> pd.DataFrame:
    frames = []
    for model, folder in MODELS.items():
        p = pd.read_csv(Path(folder) / "predictions.csv")
        p = p[(p.model == model) & p.target.isin(TARGETS)]
        if "calibrated" in p:
            p = p[~p.calibrated]  # the mean prediction is the same either way
        frames.append(p[["task", "val_strategy", "target", "model", "name", "y_true", "y_pred"]])
    p = pd.concat(frames, ignore_index=True)
    p["quantity"] = p.target.map(TARGETS)
    lift = p.quantity == "lift"
    p["error"] = np.where(lift, (p.y_pred - p.y_true).abs(), (p.y_pred - p.y_true).abs() / p.y_true)
    p["fail"] = p.error > p.quantity.map(LIMITS)
    return p


def signed_beyond(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.where(values < lo, values - lo, np.where(values > hi, values - hi, 0.0))


def distances(df: pd.DataFrame, features: list[str], runs: list[dict], val_fraction: float, seed: int) -> pd.DataFrame:
    """Per run and test case: distance beyond the training range and nearest-neighbour distance."""
    rows = []
    for r in runs:
        split = make_split(df, r["task"], r["val_strategy"], val_fraction, seed)
        tr, va, te = split.frames(df)
        fit = pd.concat([tr, va], ignore_index=True)  # final models were refit on train + val
        mean, std = fit[features].mean(), fit[features].std()
        A = ((fit[features] - mean) / std).to_numpy()
        B = ((te[features] - mean) / std).to_numpy()
        nn = np.sqrt(((B[:, None, :] - A[None, :, :]) ** 2).sum(-1)).min(1)
        if r["task"] in EXTRAPOLATED:
            col, unit = EXTRAPOLATED[r["task"]]
            beyond = signed_beyond(te[col].to_numpy(), fit[col].min(), fit[col].max()) / unit
        else:
            beyond = np.zeros(len(te))
        rows.append(pd.DataFrame({"task": r["task"], "val_strategy": r["val_strategy"], "name": te["name"].to_numpy(),
                                  "beyond": beyond, "nn_dist": nn}))
    return pd.concat(rows, ignore_index=True)


def run(config: dict, df: pd.DataFrame, raw: Path, n_jobs: int):
    from separation import separation_one

    preds = load_predictions()
    dist = distances(df, config["features"], config["runs"], config["val_fraction"], config["seed"])
    info = df[["name", "alpha_deg", "reynolds", "thickness", "max_camber", "camber_pos", "naca_family",
               "cl", "cd", "cd_pressure"]].assign(p_share=lambda d: d.cd_pressure / d.cd)
    cases = preds.merge(dist, on=["task", "val_strategy", "name"]).merge(info, on="name")
    cases["p_share_flag"] = cases.p_share > P_SHARE_FLAG

    flagged = set(info.name[info.p_share > P_SHARE_FLAG]) | set(cases.name[cases.fail])
    others = sorted(set(cases.name) - flagged)
    reference = set(np.random.default_rng(config["seed"]).choice(others, size=min(N_REFERENCE, len(others)),
                                                                 replace=False))
    names = sorted(flagged | reference)
    print(f"Wall-shear check on {len(names)} cases ({len(flagged)} flagged or failing, {len(reference)} reference)...",
          flush=True)
    sep = pd.DataFrame(Parallel(n_jobs=n_jobs)(delayed(separation_one)(str(raw), n) for n in names))
    sep["group"] = np.where(sep.name.isin(flagged), "flagged_or_failing", "reference")
    cases = cases.merge(sep[["name", "separated", "reversed_upper", "reversed_lower"]], on="name", how="left")

    counts = (cases.groupby(["task", "val_strategy", "quantity", "model"])
              .agg(n=("fail", "size"), n_fail=("fail", "sum"), median_error=("error", "median"),
                   max_error=("error", "max"))
              .reset_index())
    counts["fail_rate"] = counts.n_fail / counts.n
    return cases, sep.merge(info, on="name"), counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/uncertainty.yaml"),
                    help="Reused for runs, features, val fraction and seed")
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--raw", type=Path, default=Path("data/AirfRANS/Dataset"))
    ap.add_argument("--out", type=Path, default=Path("results/failure_modes"))
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args()
    config = yaml.safe_load(args.config.read_text())
    df = add_geometric_features(load_scalars(args.data))
    args.out.mkdir(parents=True, exist_ok=True)
    cases, sep, counts = run(config, df, args.raw, args.jobs)
    cases.to_csv(args.out / "cases.csv", index=False)
    sep.to_csv(args.out / "separation.csv", index=False)
    counts.to_csv(args.out / "failure_counts.csv", index=False)
    print(f"Wrote results to {args.out}")


if __name__ == "__main__":
    main()
