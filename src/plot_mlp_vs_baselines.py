"""MLP (single network and 5-member ensemble) against every baseline model, per task.

Usage:
    python src/plot_mlp_vs_baselines.py --out figures/mlp_vs_baselines

Filled dots: residual targets (lift on 2*pi*(alpha - alpha_L0), drag on flat-plate friction).
Hollow dots: direct targets (Cl, log Cd). The ensemble exists for the residual targets only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from explore import TEXT_2, plt  # also applies the shared style
from plot_baselines import MODEL_COLOURS, MODEL_LABELS, RUN_ORDER

ROWS = ["poly_ridge", "gp", "gp_capped", "gp_linear", "gbt", "mlp", "mlp_ensemble"]
LABELS = {**MODEL_LABELS, "mlp": "MLP, 1 network", "mlp_ensemble": "MLP, ensemble of 5"}
COLOURS = {**MODEL_COLOURS, "mlp_ensemble": "#00540e"}
QUANTITIES = {
    "lift": {"direct": "cl", "residual": "cl_res_camber", "col": "test_mae", "scale": 1.0,
             "xlabel": "test MAE in Cl"},
    "drag": {"direct": "log_cd", "residual": "log_cd_res_fp", "col": "test_mean_rel", "scale": 100.0,
             "xlabel": "test mean relative error in Cd (%)"},
}


def load(paths: list[Path]) -> pd.DataFrame:
    frames = []
    for p in paths:
        s = pd.read_csv(p / "summary.csv")
        if "mlp_ensemble" in set(s.model):
            s = s[(s.model == "mlp_ensemble") & ~s.calibrated]  # GP rows duplicate results/residual_baselines
        frames.append(s)
    s = pd.concat(frames, ignore_index=True)
    s["run"] = s.task + "/" + s.val_strategy
    return s[s.model.isin(ROWS)]


def plot(s: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(2, len(RUN_ORDER), figsize=(14, 6.6), sharey=True)
    y = np.arange(len(ROWS))[::-1]
    for row, (q, spec) in enumerate(QUANTITIES.items()):
        for col, run in enumerate(RUN_ORDER):
            ax = axes[row, col]
            d = s[s.run == run]
            ax.axhspan(-0.5, 1.5, color="#f2f2f2", zorder=0)  # MLP rows
            for yi, model in zip(y, ROWS):
                c = COLOURS[model]
                for kind, filled in (("direct", False), ("residual", True)):
                    v = d[(d.model == model) & (d.target == spec[kind])][spec["col"]]
                    if len(v):
                        ax.scatter(v.iloc[0] * spec["scale"], yi, s=38, zorder=3, linewidths=1.4,
                                   color=c if filled else "white", edgecolors=c)
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.tick_params(axis="x", labelsize=7.5)
            ax.grid(axis="y", visible=False)
            if row == 0:
                ax.set_title(run.replace("/", " · "), loc="left", fontsize=9)
            if row == 1:
                ax.set_xlabel(spec["xlabel"], fontsize=7.5, color=TEXT_2)
        axes[row, 0].set_yticks(y, [LABELS[m] for m in ROWS])
        axes[row, 0].set_ylabel(q.capitalize(), fontsize=10)
    legend = [Line2D([], [], marker="o", ls="", color=TEXT_2, label="with physics formula (residual)"),
              Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor=TEXT_2,
                     label="direct (no formula)")]
    fig.legend(handles=legend, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 1.03))
    fig.suptitle("MLP against the baseline models (log scale; shaded rows = MLP)", x=0.01, ha="left", y=1.02,
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / "mlp_vs_baselines.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, nargs="+",
                    default=[Path(p) for p in ("results/baselines", "results/mlp", "results/residual_baselines",
                                                "results/residual_mlp", "results/uncertainty")])
    ap.add_argument("--out", type=Path, default=Path("figures/mlp_vs_baselines"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    s = load(args.results)
    plot(s, args.out)
    for q, spec in QUANTITIES.items():
        w = s[s.target.isin([spec["direct"], spec["residual"]])].pivot_table(
            index=["run", "target"], columns="model", values=spec["col"]).reindex(columns=ROWS) * spec["scale"]
        print(q); print(w.round(4 if q == "lift" else 2).to_string(), "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
