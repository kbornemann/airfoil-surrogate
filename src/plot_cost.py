"""Cost figure from cost.py output.

Usage:
    python src/plot_cost.py --results results/cost --out figures/cost

cost.png
  left:  total compute time against the number of designs evaluated: CFD for every design, versus
         CFD for the training set once and the surrogate afterwards (break-even where they cross)
  middle: training time per model (lift + drag model; single core) next to one CFD run and the
          CFD runs for the training data
  right: time per prediction for every model (batch of test cases, single core) next to one CFD run
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cost import CFD_MINUTES
from explore import TEXT_2, plt  # also applies the shared style
from plot_baselines import MODEL_COLOURS

ORDER = ["poly_ridge", "gp", "gp_capped", "gp_linear", "gbt", "mlp", "mlp_ensemble", "mlp_cp"]
COLOURS = {**MODEL_COLOURS, "mlp_ensemble": "#00540e", "mlp_cp": "#5a5a5a"}
LABELS = {"poly_ridge": "Poly ridge", "gp": "GP", "gp_capped": "GP, capped", "gp_linear": "GP + linear",
          "gbt": "Boosted trees", "mlp": "MLP", "mlp_ensemble": "MLP ensemble (5)", "mlp_cp": "Cp network (256 points)"}
TASK_COLOURS = {"full": "#257de0", "scarce": "#f47230"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=Path("results/cost"))
    ap.add_argument("--out", type=Path, default=Path("figures/cost"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bench = pd.read_csv(args.results / "benchmark.csv")
    be = pd.read_csv(args.results / "break_even.csv")

    fig, (a, c, b) = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1.1, 1, 1]},
                                     layout="constrained")
    # Training a full surrogate = lift model + drag model (the Cp network on its own).
    train_s = bench.groupby(["task", "model"], sort=False).fit_s.sum()
    n = np.logspace(0, 5, 200)
    cfd_h = n * CFD_MINUTES / 60
    a.plot(n, cfd_h, color=TEXT_2, lw=2, label="CFD for every design (25 min each)")
    slowest = bench[bench.target != "cp"].groupby("task").batch_us_per_case.max()  # worst-case model
    for r in be.itertuples():
        train_h = train_s.loc[r.task].max() / 3600  # slowest model to train
        sur_h = r.data_wall_hours + train_h + n * slowest.get(r.task, 0) * 1e-6 / 3600
        a.plot(n, sur_h, color=TASK_COLOURS[r.task], lw=2,
               label=f"surrogate: {r.n_training_sims} CFD runs ({r.data_wall_hours:.0f} h) "
                     f"+ training (≤ {3600 * train_h:.0f} s)")
        a.scatter([r.break_even_queries], [r.data_wall_hours], s=40, color=TASK_COLOURS[r.task], zorder=3,
                  edgecolors="white")
        a.annotate(f"break-even\n{r.break_even_queries} designs", (r.break_even_queries, r.data_wall_hours),
                   xytext=(8, -26), textcoords="offset points", fontsize=8, color=TASK_COLOURS[r.task])
    a.set_xscale("log"); a.set_yscale("log")
    a.set_xlabel("number of designs evaluated")
    a.set_ylabel("total wall-clock time (hours, 16-core machine for CFD)")
    a.set_title("When does the surrogate pay off?", loc="left", fontsize=9.5)
    a.legend(loc="upper left", fontsize=7.5)

    y = np.arange(len(ORDER))[::-1]
    tr = train_s.loc["full"].reindex(ORDER)
    c.barh(y, tr.to_numpy(), height=0.55, color=[COLOURS[m] for m in ORDER])
    for yi, v in zip(y, tr.to_numpy()):
        c.text(v * 1.15, yi, f"{v:.2f} s" if v < 1 else f"{v:.0f} s", va="center", fontsize=8, color=TEXT_2)
    cfd_s = CFD_MINUTES * 60
    data_s = be.set_index("task").loc["full", "data_wall_hours"] * 3600
    for xv, label in ((cfd_s, "one CFD run\n25 min"), (data_s, "800 CFD runs\n(training data)\n333 h")):
        c.axvline(xv, color=TEXT_2, lw=1.5)
        c.text(xv / 1.3, y[0] + 0.45, label, ha="right", va="top", fontsize=8, color=TEXT_2)
    c.set_xscale("log")
    c.set_xlim(1e-3, data_s * 3)
    c.set_yticks(y, [LABELS[m] for m in ORDER])
    c.grid(axis="y", visible=False)
    c.set_xlabel("training time (s, one CPU core, log scale)")
    c.set_title("Training: seconds, against hundreds of hours of CFD\n(lift + drag model, 800 training cases)",
                loc="left", fontsize=9.5)

    d = bench[bench.task == "full"].groupby("model", sort=False).batch_us_per_case.max().reindex(ORDER)
    b.barh(y, d.to_numpy(), height=0.55, color=[COLOURS[m] for m in ORDER])
    for yi, v in zip(y, d.to_numpy()):
        b.text(v * 1.15, yi, f"{v:.1f} µs" if v < 100 else f"{v:.0f} µs", va="center", fontsize=8, color=TEXT_2)
    cfd_us = CFD_MINUTES * 60e6
    b.axvline(cfd_us, color=TEXT_2, lw=1.5)
    b.text(cfd_us / 1.3, y[0] + 0.45, "one CFD run\n25 min", ha="right", va="top", fontsize=8, color=TEXT_2)
    b.set_xscale("log")
    b.set_xlim(0.5, cfd_us * 3)
    b.set_yticks(y, [""] * len(ORDER))
    b.grid(axis="y", visible=False)
    b.set_xlabel("time per prediction (µs, batch on one CPU core, log scale)")
    fastest = d.min()
    def words(x):
        return f"{x / 1e9:.0f} billion" if x >= 1e9 else f"{x / 1e6:.0f} million"

    b.set_title(f"Prediction: {words(cfd_us / d.max())} to {words(cfd_us / fastest)} times faster than CFD\n"
                "(slower of the lift and drag models)", loc="left", fontsize=9.5)
    fig.suptitle("Cost: CFD vs surrogates (CFD time from the AirfRANS paper)", x=0.01, ha="left",
                 fontsize=10.5, fontweight="bold")
    fig.get_layout_engine().set(w_pad=0.08, wspace=0.02)
    fig.savefig(args.out / "cost.png")
    plt.close(fig)
    print(f"Wrote {args.out / 'cost.png'}")


if __name__ == "__main__":
    main()
