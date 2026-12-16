"""Figures for the surface-pressure (Cp) model, from train_cp.py output.

Usage:
    python src/plot_cp.py --results results/cp --data data/processed --out figures/cp

Writes:
  cp_predictions.png   predicted vs true Cp for a typical, a poor and the worst test airfoil,
                       full chord on top and a leading-edge zoom below
  cp_error.png         where along the chord the error sits, and lift from integrated Cp
                       (predicted vs true)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cp import cl_from_cp
from data import add_geometric_features, load_scalars
from explore import BLUE, DOT, MUTED, ORANGE, TEXT_2, _describe, plt  # also applies the shared style

LE_ZOOM = 0.05  # x/c range of the leading-edge zoom


def load_run(results: Path, task: str, val: str, df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    z = dict(np.load(results / f"predictions_{task}_{val}.npz"))
    rows = df.set_index("name").loc[z["names"]].reset_index()
    return z, rows


def _surfaces(z: dict, i: int, key: str):
    n = z[key].shape[1] // 2
    return z["x"][i], z[key][i, :n], z[key][i, n:]


def fig_predictions(z: dict, rows: pd.DataFrame, out: Path) -> None:
    mae = np.abs(z["cp_pred"] - z["cp_true"]).mean(1)
    order = np.argsort(mae)
    picks = [("Typical (median error)", order[len(order) // 2]),
             ("Poor (90th percentile)", order[int(0.9 * len(order))]),
             ("Worst", order[-1])]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), gridspec_kw={"height_ratios": [1.15, 1]})
    for col, (label, i) in enumerate(picks):
        x, tu, tl = _surfaces(z, i, "cp_true")
        _, pu, pl = _surfaces(z, i, "cp_pred")
        for ax in axes[:, col]:
            ax.plot(x, tu, color=BLUE, lw=1.6, label="upper, CFD")
            ax.plot(x, pu, color=BLUE, lw=1.6, ls=(0, (3, 2)), label="upper, model")
            ax.plot(x, tl, color=ORANGE, lw=1.6, label="lower, CFD")
            ax.plot(x, pl, color=ORANGE, lw=1.6, ls=(0, (3, 2)), label="lower, model")
            ax.invert_yaxis()  # suction (negative Cp) up
        axes[0, col].set_title(f"{label}: mean |ΔCp| = {mae[i]:.3f}\n{_describe(rows.iloc[i])}",
                               fontsize=8.5, loc="left")
        axes[0, col].axvspan(x.min(), LE_ZOOM, color="#f2f2f2", zorder=0)
        zoom = axes[1, col]
        zoom.set_xlim(x.min(), LE_ZOOM)
        m = x <= LE_ZOOM
        vals = np.concatenate([tu[m], tl[m], pu[m], pl[m]])
        pad = 0.06 * (vals.max() - vals.min())
        zoom.set_ylim(vals.max() + pad, vals.min() - pad)
        zoom.set_xlabel("x / chord")
        zoom.set_title(f"Leading edge (shaded region above), x/c < {LE_ZOOM}", fontsize=8.5, loc="left",
                       color=TEXT_2)
    axes[0, 0].set_ylabel("Cp (suction up)")
    axes[1, 0].set_ylabel("Cp (suction up)")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.suptitle("Cp model on the full test set: solid = CFD, dashed = model",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "cp_predictions.png")
    plt.close(fig)


def fig_error(z: dict, rows: pd.DataFrame, out: Path) -> None:
    err = np.abs(z["cp_pred"] - z["cp_true"])
    n = err.shape[1] // 2
    x = z["x"].mean(0)  # stations are the same fractions of chord for every airfoil
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))

    a.plot(x[1:], err[:, :n].mean(0)[1:], color=BLUE, label="upper surface")
    a.plot(x[1:], err[:, n:].mean(0)[1:], color=ORANGE, label="lower surface")
    a.set_xscale("log")
    a.set_xlabel("x / chord (log scale)")
    a.set_ylabel("mean |ΔCp| over test airfoils")
    a.set_title("Error is concentrated at the leading edge", loc="left")
    a.axvline(0.02, color=MUTED, lw=1, ls=":")
    a.text(0.021, a.get_ylim()[1] * 0.95, "x/c = 0.02", color=TEXT_2, fontsize=8, va="top")
    a.legend(loc="upper right")

    alpha = rows["alpha_deg"].to_numpy()
    ds = {k: z[k] for k in ("x", "y_upper", "y_lower")}
    cl_true = cl_from_cp(ds, z["cp_true"], alpha)
    cl_pred = z["cl_from_cp_pred"]
    lo, hi = min(cl_true.min(), cl_pred.min()), max(cl_true.max(), cl_pred.max())
    b.plot([lo, hi], [lo, hi], color=MUTED, lw=1, zorder=1)
    b.scatter(cl_true, cl_pred, color=BLUE, zorder=2, **DOT)
    b.set_aspect("equal")
    b.set_xlabel("pressure lift from CFD Cp")
    b.set_ylabel("pressure lift from predicted Cp")
    b.set_title(f"Physics check: integrated lift, MAE = {np.abs(cl_pred - cl_true).mean():.3f}", loc="left")

    fig.suptitle("Cp model on the full test set (200 airfoils)", x=0.01, ha="left", fontsize=10.5,
                 fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "cp_error.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results/cp"))
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("figures/cp"))
    ap.add_argument("--task", default="full")
    ap.add_argument("--val", default="random")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = add_geometric_features(load_scalars(args.data))
    z, rows = load_run(args.results, args.task, args.val, df)
    fig_predictions(z, rows, args.out)
    fig_error(z, rows, args.out)
    print(f"Wrote figures to {args.out}")


if __name__ == "__main__":
    main()
