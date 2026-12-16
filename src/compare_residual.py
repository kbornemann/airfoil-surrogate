"""Direct vs residual (physics-prior) models: one table and two dot-plot figures.

Usage:
    python src/compare_residual.py --direct results/baselines results/mlp \
        --residual results/residual_baselines results/residual_mlp --out figures/residual

Writes:
  residual_comparison.csv   test error of every model x task for each target variant
  residual_lift.png         lift MAE: direct vs Cl - 2*pi*alpha vs Cl - 2*pi*(alpha - alpha_L0)
  residual_drag.png         drag mean relative error: log Cd vs log(Cd / flat-plate Cd)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from explore import AQUA, BLUE, MUTED, ORANGE, TEXT_2, plt  # also applies the shared style

MODELS = ["poly_ridge", "gp", "gp_capped", "gp_linear", "gbt", "mlp"]
MODEL_LABEL = {"poly_ridge": "Poly ridge", "gp": "GP", "gp_capped": "GP capped", "gp_linear": "GP + linear",
               "gbt": "Boosted trees", "mlp": "MLP"}
RUNS = ["full/random", "scarce/random", "reynolds/random", "reynolds/edge", "aoa/random", "aoa/edge"]
VARIANTS = {
    "lift": [("cl", "direct Cl", MUTED), ("cl_res_thin", "Cl − 2πα", ORANGE),
             ("cl_res_camber", "Cl − 2π(α − α_L0)", BLUE)],
    "drag": [("log_cd", "direct log Cd", MUTED), ("log_cd_res_fp", "log(Cd / flat plate)", AQUA)],
}
METRIC = {"lift": ("test_mae", "test MAE in Cl", 1.0), "drag": ("test_mean_rel", "test mean relative error in Cd (%)", 100.0)}


def load(folders: list[Path]) -> pd.DataFrame:
    s = pd.concat([pd.read_csv(f / "summary.csv") for f in folders], ignore_index=True)
    s["run"] = s.task + "/" + s.val_strategy
    return s


def table(s: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for kind, variants in VARIANTS.items():
        col, _, scale = METRIC[kind]
        for target, label, _ in variants:
            sub = s[s.target == target]
            for _, r in sub.iterrows():
                rows.append({"quantity": kind, "variant": label, "run": r.run, "model": r.model,
                             "test_error": r[col] * scale})
    return pd.DataFrame(rows)


def fig(t: pd.DataFrame, kind: str, out: Path) -> None:
    col, xlabel, _ = METRIC[kind]
    variants = VARIANTS[kind]
    fig, axes = plt.subplots(1, len(RUNS), figsize=(14, 3.6), sharey=True)
    y = np.arange(len(MODELS))[::-1]
    sub = t[t.quantity == kind]
    for ax, run in zip(axes, RUNS):
        d = sub[sub.run == run]
        vals = {v: d[d.variant == label].set_index("model").test_error.reindex(MODELS).to_numpy()
                for v, label, _ in variants}
        lo = np.nanmin(np.column_stack(list(vals.values())), axis=1)
        hi = np.nanmax(np.column_stack(list(vals.values())), axis=1)
        ax.hlines(y, lo, hi, color="#e0e0e0", lw=2, zorder=1)
        for v, label, color in variants:
            ax.scatter(vals[v], y, s=36, color=color, edgecolors="white", linewidths=1, zorder=3, label=label)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.tick_params(axis="x", labelsize=7.5)
        ax.set_title(run.replace("/", " · "), loc="left", fontsize=9)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [MODEL_LABEL[m] for m in MODELS])
    fig.supxlabel(xlabel + " (log scale)", fontsize=9, color=TEXT_2)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=len(variants), bbox_to_anchor=(1.0, 1.04))
    title = "Lift: does subtracting thin-airfoil theory help?" if kind == "lift" else \
        "Drag: does dividing by flat-plate friction help?"
    fig.suptitle(title, x=0.01, ha="left", y=1.02, fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out / f"residual_{kind}.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--direct", type=Path, nargs="+", default=[Path("results/baselines"), Path("results/mlp")])
    ap.add_argument("--residual", type=Path, nargs="+",
                    default=[Path("results/residual_baselines"), Path("results/residual_mlp")])
    ap.add_argument("--out", type=Path, default=Path("figures/residual"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    s = load(args.direct + args.residual)
    t = table(s)
    t.to_csv(args.out / "residual_comparison.csv", index=False)
    for kind in VARIANTS:
        fig(t, kind, args.out)
        wide = t[t.quantity == kind].pivot_table(index=["run", "model"], columns="variant", values="test_error")
        print(wide.round(4 if kind == "lift" else 2).to_string(), "\n")
    po = s[s.model == "physics_only"]
    print("Formula alone (no fitting):")
    print(po.pivot_table(index="run", columns="target", values=["test_mae", "test_mean_rel"]).round(4).to_string())
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
