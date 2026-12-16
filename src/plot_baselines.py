"""Comparison figures from one or more result folders (train_baselines.py / train_mlp.py output).

Usage:
    python src/plot_baselines.py --results results/baselines results/mlp --data data/processed --out figures/baselines

Writes:
  errors_by_task.png   test error of every model on every task (Cl MAE, Cd mean relative error)
  parity_full.png      predicted vs true Cl and Cd on the 'full' test set, one panel per model
  aoa_extrapolation.png  Cl error vs angle of attack on the 'aoa' test set, training band shaded
  refit_comparison.png   train-only vs train+val final models (needs --compare-train-only)
Drag panels use the log-Cd models (scored in Cd units).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import explore  # noqa: E402,F401  (applies the shared matplotlib style)
from data import load_scalars  # noqa: E402
from explore import BLUE, MUTED, TEXT_2  # noqa: E402

# Fixed categorical order (reference palette): colour follows the model, whatever subset is shown.
MODEL_COLOURS = {"poly_ridge": "#257de0", "gp": "#f47230", "gp_capped": "#00b894",
                 "gp_linear": "#f2a600", "gbt": "#ee7fac", "mlp": "#008a17"}
MODEL_LABELS = {"poly_ridge": "Poly ridge", "gp": "GP", "gp_capped": "GP, capped",
                "gp_linear": "GP + linear", "gbt": "Boosted trees", "mlp": "MLP"}
RUN_ORDER = ["full/random", "scarce/random", "reynolds/random", "reynolds/edge", "aoa/random", "aoa/edge"]


def _models_present(df: pd.DataFrame) -> list[str]:
    return [m for m in MODEL_COLOURS if m in set(df.model)]


def fig_errors_by_task(summary: pd.DataFrame, out: Path) -> None:
    s = summary.assign(run=summary.task + "/" + summary.val_strategy)
    models = _models_present(s)
    panels = [("cl", "test_mae", "Lift: mean absolute error in Cl", 1.0),
              ("log_cd", "test_mean_rel", "Drag (log-Cd models): mean relative error, %", 100.0)]
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    x = np.arange(len(RUN_ORDER))
    width = 0.8 / len(models)
    for ax, (target, col, title, scale) in zip(axes, panels):
        t = s[s.target == target].set_index(["run", "model"])[col] * scale
        for i, m in enumerate(models):
            vals = [t.get((r, m), np.nan) for r in RUN_ORDER]
            ax.bar(x + (i - (len(models) - 1) / 2) * width, vals, width * 0.92,
                   color=MODEL_COLOURS[m], label=MODEL_LABELS[m])
        ax.set_yscale("log")
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].legend(ncol=len(models), loc="upper left", bbox_to_anchor=(0, 1.32))
    axes[1].set_xticks(x, [r.replace("/", "\n") for r in RUN_ORDER])
    axes[1].set_xlabel("task / validation strategy (log scale on both panels)")
    fig.savefig(out / "errors_by_task.png")
    plt.close(fig)


def fig_parity_full(pred: pd.DataFrame, out: Path) -> None:
    p = pred[(pred.task == "full")]
    models = _models_present(p)
    fig, axes = plt.subplots(2, len(models), figsize=(3.1 * len(models), 6.2), squeeze=False)
    for j, m in enumerate(models):
        for i, (target, label) in enumerate([("cl", "Cl"), ("log_cd", "Cd")]):
            ax = axes[i, j]
            d = p[(p.model == m) & (p.target == target)]
            lo, hi = min(d.y_true.min(), d.y_pred.min()), max(d.y_true.max(), d.y_pred.max())
            ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--")
            ax.scatter(d.y_true, d.y_pred, s=10, color=MODEL_COLOURS[m], linewidths=0.3, edgecolors="white")
            err = np.abs(d.y_pred - d.y_true)
            note = f"MAE {err.mean():.3f}" if target == "cl" else f"mean rel {100 * (err / d.y_true).mean():.1f}%"
            ax.text(0.04, 0.94, note, transform=ax.transAxes, va="top", fontsize=8, color=TEXT_2)
            ax.set_aspect("equal")
            if i == 0:
                ax.set_title(MODEL_LABELS[m])
            ax.set_xlabel(f"true {label}")
            if j == 0:
                ax.set_ylabel(f"predicted {label}")
    fig.suptitle("Parity on the 'full' test set (200 airfoils); dashed line = perfect", x=0.01, ha="left")
    fig.savefig(out / "parity_full.png")
    plt.close(fig)


def fig_aoa_extrapolation(pred: pd.DataFrame, scalars: pd.DataFrame, out: Path) -> None:
    p = pred[(pred.task == "aoa") & (pred.val_strategy == "random") & (pred.target == "cl")]
    p = p.merge(scalars[["name", "alpha_deg"]], on="name")
    train_alpha = scalars.loc[scalars.aoa_train, "alpha_deg"]
    models = _models_present(p)
    fig, axes = plt.subplots(1, len(models), figsize=(3.1 * len(models), 3.2), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        d = p[p.model == m]
        ax.axvspan(train_alpha.min(), train_alpha.max(), color="#f2f2f2", lw=0)
        ax.scatter(d.alpha_deg, np.abs(d.y_pred - d.y_true), s=10, color=MODEL_COLOURS[m],
                   linewidths=0.3, edgecolors="white")
        ax.set_title(MODEL_LABELS[m])
        ax.set_xlabel("α (deg)")
        ax.set_xlim(-5.5, 15.5)
    axes[0, 0].set_ylabel("|Cl error|")
    axes[0, 0].text(5, axes[0, 0].get_ylim()[1] * 0.92, "training range", ha="center", fontsize=8, color=TEXT_2)
    fig.suptitle("Extrapolation in angle of attack ('aoa' task): test airfoils lie outside the grey band",
                 x=0.01, y=1.04, ha="left")
    fig.savefig(out / "aoa_extrapolation.png")
    plt.close(fig)


def fig_refit_comparison(train_only: pd.DataFrame, refit: pd.DataFrame, out: Path) -> None:
    """Test error per model and run: final model trained on train only vs on train + val."""
    a = train_only.assign(run=train_only.task + "/" + train_only.val_strategy)
    b = refit.assign(run=refit.task + "/" + refit.val_strategy)
    b = b[b.model.isin(set(a.model))]  # only models that have a train-only run to compare with
    models = _models_present(b)
    panels = [("cl", "test_mae", "Cl mean abs. error", 1.0), ("log_cd", "test_mean_rel", "Cd mean rel. error, %", 100.0)]
    x = np.arange(len(RUN_ORDER))
    fig, axes = plt.subplots(2, len(models), figsize=(3.0 * len(models), 6.4), sharey="row", squeeze=False)
    for i, (target, col, ylabel, scale) in enumerate(panels):
        ta = a[a.target == target].set_index(["run", "model"])[col] * scale
        tb = b[b.target == target].set_index(["run", "model"])[col] * scale
        for j, m in enumerate(models):
            ax = axes[i, j]
            va = np.array([ta.get((r, m), np.nan) for r in RUN_ORDER])
            vb = np.array([tb.get((r, m), np.nan) for r in RUN_ORDER])
            c = MODEL_COLOURS[m]
            ax.vlines(x, np.minimum(va, vb), np.maximum(va, vb), color=c, lw=1.5, alpha=0.6)
            ax.scatter(x, va, s=36, facecolors="white", edgecolors=c, linewidths=1.5, zorder=3, label="train only")
            ax.scatter(x, vb, s=36, color=c, edgecolors="white", linewidths=0.6, zorder=4, label="train + val")
            ax.set_yscale("log")
            ax.set_xticks(x, [r.replace("/", "\n") for r in RUN_ORDER], fontsize=7, rotation=0)
            ax.grid(axis="x", visible=False)
            if i == 0:
                ax.set_title(MODEL_LABELS[m])
            if j == 0:
                ax.set_ylabel(ylabel + " (log)")
    axes[0, 0].legend(loc="upper left", fontsize=7.5, handletextpad=0.3)
    fig.suptitle("Final model trained on train only (open) vs train + validation (filled); same hyperparameters",
                 x=0.01, y=1.02, ha="left")
    fig.tight_layout()
    fig.savefig(out / "refit_comparison.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, nargs="+", default=[Path("results/baselines"), Path("results/mlp")],
                    help="One or more result folders; their models are shown side by side")
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("figures/baselines"))
    ap.add_argument("--compare-train-only", type=Path, default=Path("results/baselines_train_only"),
                    help="Train-only run to compare against (skipped if the folder does not exist)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    folders = [r for r in args.results if (r / "summary.csv").exists()]
    summary = pd.concat([pd.read_csv(r / "summary.csv") for r in folders], ignore_index=True)
    pred = pd.concat([pd.read_csv(r / "predictions.csv") for r in folders], ignore_index=True)
    if summary.duplicated(["task", "val_strategy", "target", "model"]).any():
        raise ValueError("The same model appears in more than one results folder")
    scalars = load_scalars(args.data)
    fig_errors_by_task(summary, args.out)
    fig_parity_full(pred, args.out)
    fig_aoa_extrapolation(pred, scalars, args.out)
    if (args.compare_train_only / "summary.csv").exists():
        fig_refit_comparison(pd.read_csv(args.compare_train_only / "summary.csv"), summary, args.out)
    print(f"Wrote figures to {args.out}")


if __name__ == "__main__":
    main()
