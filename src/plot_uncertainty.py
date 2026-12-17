"""Figures for the uncertainty comparison (uncertainty.py output).

Usage:
    python src/plot_uncertainty.py --results results/uncertainty --out figures/uncertainty

Writes:
  calibration.png      observed vs promised coverage of the central intervals, per task;
                       on the diagonal = honest, below = overconfident, above = too cautious
  error_vs_sigma.png   |error| against predicted sigma for every test case (full and aoa/edge):
                       does a large sigma point at a large error?
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from explore import MUTED, TEXT_2, plt  # also applies the shared style
from plot_baselines import MODEL_COLOURS, RUN_ORDER

COLOURS = {"mlp_ensemble": MODEL_COLOURS["mlp"], "gp": MODEL_COLOURS["gp"],
           "gp_capped": MODEL_COLOURS["gp_capped"], "gp_linear": MODEL_COLOURS["gp_linear"]}
LABELS = {"mlp_ensemble": "MLP ensemble (5)", "gp": "GP", "gp_capped": "GP, capped", "gp_linear": "GP + linear"}
TARGETS = {"cl_res_camber": "Lift", "log_cd_res_fp": "Drag"}


def fig_calibration(curves: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, len(RUN_ORDER), figsize=(14, 5.4), sharex=True, sharey=True)
    for row, (target, tlabel) in enumerate(TARGETS.items()):
        for col, run in enumerate(RUN_ORDER):
            ax = axes[row, col]
            task, val = run.split("/")
            ax.plot([0, 1], [0, 1], color=MUTED, lw=1, zorder=1)
            d = curves[(curves.target == target) & (curves.task == task) & (curves.val_strategy == val)]
            for model in COLOURS:
                for cal, style in ((False, dict(lw=1.0, ls=(0, (2, 2)), alpha=0.7)), (True, dict(lw=1.8))):
                    c = d[(d.model == model) & (d.calibrated == cal)]
                    ax.plot(np.r_[0, c.expected, 1], np.r_[0, c.observed, 1], color=COLOURS[model],
                            label=LABELS[model] if cal else None, **style)
            ax.set_aspect("equal")
            ax.set_xlim(0, 1); ax.set_ylim(0, 1)
            ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
            if row == 0:
                ax.set_title(run.replace("/", " · "), loc="left", fontsize=9)
            if col == 0:
                ax.set_ylabel(f"{tlabel}\nobserved coverage")
    for ax in axes[1]:
        ax.set_xlabel("promised coverage")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], color=TEXT_2, lw=1.0, ls=(0, (2, 2)))); labels.append("before recalibration")
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Are the uncertainty intervals honest after recalibration? (below the diagonal = overconfident)",
                 x=0.01, ha="left", y=1.02, fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "calibration.png")
    plt.close(fig)


def fig_error_vs_sigma(preds: pd.DataFrame, summary: pd.DataFrame, out: Path) -> None:
    preds, summary = preds[preds.calibrated], summary[summary.calibrated]  # recalibrated sigma
    runs = [("full", "random"), ("aoa", "edge")]
    models = ["mlp_ensemble", "gp_linear"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.8))
    for row, (target, tlabel) in enumerate(TARGETS.items()):
        for k, ((task, val), model) in enumerate([(r, m) for r in runs for m in models]):
            ax = axes[row, k]
            d = preds[(preds.target == target) & (preds.task == task) & (preds.val_strategy == val) & (preds.model == model)]
            err, sig = np.abs(d.z_true - d.z_mu).to_numpy(), d.z_sigma.to_numpy()
            ax.scatter(sig, np.maximum(err, 1e-6), s=10, color=COLOURS[model], edgecolors="white", linewidths=0.3, zorder=2)
            lo = min(sig.min(), np.maximum(err, 1e-6).min()); hi = max(sig.max(), err.max())
            xs = np.array([lo, hi])
            ax.plot(xs, xs, color=MUTED, lw=1, zorder=1)
            ax.plot(xs, 1.645 * xs, color=MUTED, lw=1, ls=":", zorder=1)
            ax.set_xscale("log"); ax.set_yscale("log")
            s = summary[(summary.target == target) & (summary.task == task) & (summary.val_strategy == val) & (summary.model == model)].iloc[0]
            ax.set_title(f"{task} · {val} · {LABELS[model]}\nrank corr = {s.spearman_err_sigma:.2f}, "
                         f"90% coverage = {s.coverage_90:.2f}", loc="left", fontsize=8.5)
            unit = "Cl" if target.startswith("cl") else "log Cd"
            ax.set_xlabel(f"predicted σ ({unit})", fontsize=8)
            if k == 0:
                ax.set_ylabel(f"{tlabel}\n|error| ({unit})")
    axes[0, 0].text(0.03, 0.97, "solid: error = σ\ndotted: edge of 90% interval", transform=axes[0, 0].transAxes,
                    va="top", fontsize=7.5, color=TEXT_2)
    fig.suptitle("Does a larger predicted uncertainty point at a larger error? (recalibrated σ)", x=0.01, ha="left",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "error_vs_sigma.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results/uncertainty"))
    ap.add_argument("--out", type=Path, default=Path("figures/uncertainty"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    fig_calibration(pd.read_csv(args.results / "calibration.csv"), args.out)
    fig_error_vs_sigma(pd.read_csv(args.results / "predictions.csv"), pd.read_csv(args.results / "summary.csv"), args.out)
    print(f"Wrote figures to {args.out}")


if __name__ == "__main__":
    main()
