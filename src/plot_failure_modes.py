"""Figures for the extrapolation and failure-mode analysis (failure_modes.py output).

Usage:
    python src/plot_failure_modes.py --results results/failure_modes --data data/processed --out figures/failure_modes

Writes:
  extrapolation.png   median error against distance outside the training range (Re, alpha)
  separation.png      where separated flow occurs, and how much more often models fail there
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data import add_geometric_features, load_scalars
from explore import MUTED, TEXT_2, plt  # also applies the shared style
from failure_modes import LIMITS
from plot_baselines import MODEL_COLOURS

MODELS = ["poly_ridge", "gp_linear", "gbt", "mlp_ensemble"]
COLOURS = {**{m: MODEL_COLOURS[m] for m in MODELS[:3]}, "mlp_ensemble": MODEL_COLOURS["mlp"]}
LABELS = {"poly_ridge": "Poly ridge", "gp_linear": "GP + linear", "gbt": "Boosted trees", "mlp_ensemble": "MLP ensemble"}
BINS = {"reynolds": np.array([-1.0, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1.0]),
        "aoa": np.array([-2.5, -2.0, -1.5, -1.0, -0.5, 0, 0.5, 1.0, 1.5, 2.0, 2.5])}
XLABEL = {"reynolds": "Re outside training range (millions)\n← below 3 M     above 5 M →",
          "aoa": "α outside training range (degrees)\n← below −2.5°     above 12.5° →"}


def _style_error_axis(ax, quantity):
    ax.set_yscale("log")
    ax.axhline(LIMITS[quantity] * (100 if quantity == "drag" else 1), color=MUTED, ls=(0, (4, 3)), lw=1)


def fig_extrapolation(cases: pd.DataFrame, out: Path) -> None:
    c = cases[cases.val_strategy == "random"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2))
    for row, q in enumerate(["lift", "drag"]):
        scale = 100 if q == "drag" else 1
        for col, task in enumerate(["reynolds", "aoa"]):
            ax = axes[row, col]
            d = c[(c.task == task) & (c.quantity == q)]
            edges = BINS[task]
            centres = 0.5 * (edges[1:] + edges[:-1])
            idx = np.clip(np.digitize(d.beyond, edges) - 1, 0, len(centres) - 1)
            for m in MODELS:
                sel = (d.model == m).to_numpy()
                med = [np.median(d.error.to_numpy()[sel & (idx == i)]) * scale if np.any(sel & (idx == i)) else np.nan
                       for i in range(len(centres))]
                lo, hi = np.array(med[: len(med) // 2]), np.array(med[len(med) // 2:])
                ax.plot(centres[: len(med) // 2], lo, color=COLOURS[m], marker="o", ms=4, label=LABELS[m])
                ax.plot(centres[len(med) // 2:], hi, color=COLOURS[m], marker="o", ms=4)
            ax.axvline(0, color=TEXT_2, lw=0.8)
            _style_error_axis(ax, q)
            ax.set_xlabel(XLABEL[task], fontsize=8)
            if row == 0:
                ax.set_title(f"{task} task: extrapolation", loc="left", fontsize=9)
        axes[row, 0].set_ylabel("median |ΔCl|" if q == "lift" else "median relative Cd error (%)")
    axes[0, 0].legend(loc="upper center", fontsize=8)
    axes[0, 1].text(0.02, LIMITS["lift"] * 1.1, "failure limit", transform=axes[0, 1].get_yaxis_transform(),
                    ha="left", va="bottom", fontsize=7.5, color=TEXT_2)
    fig.suptitle("How error grows away from the training data (log scale)", x=0.01, ha="left",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "extrapolation.png")
    plt.close(fig)


def fig_separation(cases: pd.DataFrame, sep: pd.DataFrame, df: pd.DataFrame, out: Path) -> None:
    fig = plt.figure(figsize=(13, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.3, 1, 1])
    ax = fig.add_subplot(gs[0])
    separated = set(sep.name[sep.separated])
    s = df.name.isin(separated).to_numpy()
    ax.scatter(df.alpha_deg[~s], df.thickness[~s], s=8, color="#d0d0d0", linewidths=0, label="attached / not flagged")
    ax.scatter(df.alpha_deg[s], df.thickness[s], s=14, color="#c0392b", edgecolors="white", linewidths=0.3,
               label=f"separated (wall shear), {s.sum()} cases")
    ax.set_xlabel("angle of attack α (°)")
    ax.set_ylabel("thickness (% chord)")
    ax.set_title("Where the flow separates (all 1000 cases)", loc="left", fontsize=9)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=7.5)

    c = cases[cases.val_strategy == "random"].assign(sep=lambda d: d.separated.fillna(False).astype(bool))
    for k, q in enumerate(["lift", "drag"]):
        ax = fig.add_subplot(gs[k + 1])
        rate = c[c.quantity == q].groupby(["model", "sep"]).fail.mean().unstack() * 100
        y = np.arange(len(MODELS))[::-1]
        for yi, m in zip(y, MODELS):
            a, b = rate.loc[m, False], rate.loc[m, True]
            ax.plot([a, b], [yi, yi], color="#e0e0e0", lw=2, zorder=1)
            ax.scatter(a, yi, s=40, color="white", edgecolors=COLOURS[m], linewidths=1.5, zorder=3)
            ax.scatter(b, yi, s=40, color=COLOURS[m], edgecolors="white", linewidths=1, zorder=3)
        ax.set_yticks(y, [LABELS[m] for m in MODELS] if k == 0 else [""] * len(MODELS))
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("test cases failing (%)")
        lim = f"|ΔCl| > {LIMITS['lift']}" if q == "lift" else f"Cd error > {LIMITS['drag']:.0%}"
        ax.set_title(f"{q.capitalize()}: fail rate ({lim})\nhollow = attached, filled = separated", loc="left", fontsize=9)
    fig.suptitle("Separated flow is where the models fail", x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "separation.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results/failure_modes"))
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("figures/failure_modes"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases = pd.read_csv(args.results / "cases.csv")
    sep = pd.read_csv(args.results / "separation.csv")
    df = add_geometric_features(load_scalars(args.data))
    fig_extrapolation(cases, args.out)
    fig_separation(cases, sep, df, args.out)
    print(f"Wrote figures to {args.out}")


if __name__ == "__main__":
    main()
