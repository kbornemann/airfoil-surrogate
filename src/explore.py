"""Week-1 exploration figures from the extracted AirfRANS tables.

Usage:
    python src/explore.py --data data/processed --out figures/exploration

Writes one PNG per question:
  split_coverage.png   where each official split puts its train/test sims in (Re, alpha)
  airfoil_shapes.png   sample outlines of each NACA family + thickness/camber distributions
  cp_examples.png      Cp along the surface for three matched pairs of airfoils
  cl_vs_alpha.png      lift curve, coloured by camber, against thin airfoil theory
  cd_breakdown.png     drag vs Re and the viscous share of drag vs alpha
  distributions.png    histograms of Cl and Cd
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from airfrans.naca_generator import camber_line  # noqa: E402
from data import SurfaceData, load_scalars  # noqa: E402

# Reference palette (light mode). Categorical: max three hues per scatter.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, GRID, MUTED = "#191919", "#666666", "#e6e6e6", "#b3b3b3"
SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#b6d5f8", "#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"])

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "axes.titlecolor": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 2,
})
DOT = dict(s=10, linewidths=0.3, edgecolors="white")


def max_camber(row: pd.Series) -> float:
    """Maximum camber-line height (fraction of chord), comparable across NACA families."""
    x = np.linspace(0, 1, 401)
    params = [row.naca4_m, row.naca4_p] if row.naca_family == 4 else [row.naca5_l, row.naca5_p, row.naca5_q]
    return float(np.abs(camber_line(np.array(params), x)[0]).max())


def split_upper_lower(xyc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Surface is ordered TE -> upper -> LE -> lower; cut at the leading edge."""
    le = int(np.argmin(xyc[:, 0]))
    return xyc[: le + 1], xyc[le:]


def fig_split_coverage(df: pd.DataFrame, out: Path) -> None:
    panels = [("full", "full_train", "full_test"), ("scarce", "scarce_train", "full_test"),
              ("reynolds", "reynolds_train", "reynolds_test"), ("aoa", "aoa_train", "aoa_test")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3), sharex=True, sharey=True)
    for ax, (task, tr, te) in zip(axes, panels):
        for col, colour, label in [(tr, BLUE, "train"), (te, ORANGE, "test")]:
            d = df[df[col]]
            ax.scatter(d.reynolds / 1e6, d.alpha_deg, c=colour, label=f"{label} ({len(d)})", **DOT)
        ax.set_title(task)
        ax.set_xlabel("Re (millions)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, handletextpad=0.2)
    axes[0].set_ylabel("angle of attack α (deg)")
    fig.suptitle("Official AirfRANS splits in (Re, α)", x=0.01, y=1.06, ha="left")
    fig.savefig(out / "split_coverage.png")
    plt.close(fig)


def fig_airfoil_shapes(df: pd.DataFrame, surf: SurfaceData, out: Path) -> None:
    rng = np.random.default_rng(0)
    fig = plt.figure(figsize=(12, 5.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.45, wspace=0.18)
    for i, fam in enumerate([4, 5]):
        ax = fig.add_subplot(gs[0, i])
        names = rng.choice(df.loc[df.naca_family == fam, "name"], size=12, replace=False)
        for n in names:
            xyc = surf[n]
            ax.plot(np.append(xyc[:, 0], xyc[0, 0]), np.append(xyc[:, 1], xyc[0, 1]), color=BLUE, lw=0.8, alpha=0.7)
        ax.set_aspect("equal")
        ax.set_title(f"NACA {fam}-digit: 12 random outlines")
        ax.set_xlabel("x / chord")
    ax_t = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    bins_t = np.linspace(df.thickness.min(), df.thickness.max(), 25)
    bins_c = np.linspace(0, df.max_camber.max() * 100, 25)
    for fam, colour in [(4, BLUE), (5, ORANGE)]:
        d = df[df.naca_family == fam]
        ax_t.hist(d.thickness, bins=bins_t, color=colour, alpha=0.6, label=f"{fam}-digit", edgecolor="white", lw=0.5)
        ax_c.hist(d.max_camber * 100, bins=bins_c, color=colour, alpha=0.6, label=f"{fam}-digit", edgecolor="white", lw=0.5)
    ax_t.set_xlabel("thickness (% chord)")
    ax_c.set_xlabel("max camber (% chord)")
    for ax in (ax_t, ax_c):
        ax.set_ylabel("simulations")
        ax.legend()
    fig.savefig(out / "airfoil_shapes.png")
    plt.close(fig)


def _best_pair(a: pd.DataFrame, b: pd.DataFrame, cost) -> tuple[pd.Series, pd.Series]:
    """Brute-force the pair (row of a, row of b) with the lowest cost(ra, rb)."""
    best = min(((cost(ra, rb), i, j) for i, ra in a.iterrows() for j, rb in b.iterrows()), key=lambda t: t[0])
    return a.loc[best[1]], b.loc[best[2]]


def cp_comparison_pairs(df: pd.DataFrame) -> list[tuple[str, pd.Series, pd.Series]]:
    """Three matched pairs; each differs mainly in the property named in its title."""
    sym, cambered = df[df.max_camber < 1e-4], df[df.max_camber > 0.04]
    p1 = _best_pair(sym, cambered, lambda a, b: abs(a.alpha_deg - b.alpha_deg)
                    + 0.2 * abs(a.thickness - b.thickness) + 0.3 * abs(a.alpha_deg - 5))

    high = df[df.alpha_deg > 12.5]
    p2 = _best_pair(high[high.thickness < 7], high[high.thickness > 17],
                    lambda a, b: abs(a.alpha_deg - b.alpha_deg) + 30 * abs(a.max_camber - b.max_camber)
                    - 0.2 * min(a.alpha_deg, b.alpha_deg))

    worst = df.loc[df.cd.idxmax()]
    near = df[(df.alpha_deg - worst.alpha_deg).abs() < 1]
    band = near[((near.alpha_deg - worst.alpha_deg).abs() < 0.6) & near.thickness.between(10, 14)
                & (near.name != worst["name"])]
    normal = band.iloc[(band.cd - near.cd.median()).abs().argmin()]

    return [("Symmetric vs cambered, same angle", *p1),
            ("Thin vs thick, high angle", *p2),
            ("Highest-drag case vs a typical one, same angle", worst, normal)]


def _describe(r: pd.Series) -> str:
    shape = "symmetric" if r.max_camber < 1e-4 else f"{r.max_camber * 100:.1f}% camber"
    return (f"{r.thickness:.1f}% thick, {shape}\n"
            f"α = {r.alpha_deg:.1f}°, Re = {r.reynolds / 1e6:.1f}M, Cl = {r.cl:.2f}, Cd = {r.cd:.4f}")


def fig_cp_examples(df: pd.DataFrame, surf: SurfaceData, out: Path) -> None:
    """Three matched pairs of Cp distributions, with each airfoil's outline inset."""
    pairs = cp_comparison_pairs(df)
    fig = plt.figure(figsize=(10, 11.5))
    subfigs = fig.subfigures(len(pairs), 1, hspace=0.04)
    for sf, (heading, a, b) in zip(subfigs, pairs):
        axes = sf.subplots(1, 2, sharey=True)
        for ax, r in zip(axes, (a, b)):
            xyc = surf[r["name"]]
            upper, lower = split_upper_lower(xyc)
            ax.plot(upper[:, 0], upper[:, 2], color=BLUE, lw=1.5, label="upper")
            ax.plot(lower[:, 0], lower[:, 2], color=ORANGE, lw=1.5, label="lower")
            ax.set_title(_describe(r), fontsize=8.5, loc="left")
            ax.set_xlabel("x / chord")
            inset = ax.inset_axes([0.55, 0.66, 0.42, 0.3])
            inset.fill(xyc[:, 0], xyc[:, 1], color="#e6e6e6", ec=TEXT_2, lw=0.8)
            inset.set_aspect("equal")
            inset.set_xlim(-0.03, 1.03)
            inset.set_ylim(-0.12, 0.16)
            inset.axis("off")
        axes[0].invert_yaxis()  # aerodynamics convention: suction (negative Cp) up
        axes[0].set_ylabel("Cp (suction up)")
        sf.subplots_adjust(top=0.80, bottom=0.14)
        sf.suptitle(heading, x=0.01, y=0.99, ha="left", fontsize=10.5, fontweight="bold")
    subfigs[0].axes[0].legend(loc="lower right")
    fig.savefig(out / "cp_examples.png")
    plt.close(fig)


def fig_cl_vs_alpha(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    sc = ax.scatter(df.alpha_deg, df.cl, c=df.max_camber * 100, cmap=SEQ, **DOT)
    a = np.linspace(df.alpha_deg.min(), df.alpha_deg.max(), 50)
    ax.plot(a, 2 * np.pi * np.deg2rad(a), color=TEXT_2, lw=1.2, ls="--")
    ax.annotate("thin airfoil theory,\nno camber: 2πα", xy=(4, 2 * np.pi * np.deg2rad(4)),
                xytext=(8, -0.35), color=TEXT_2, fontsize=8, arrowprops=dict(arrowstyle="-", color=MUTED))
    fig.colorbar(sc, ax=ax, label="max camber (% chord)")
    ax.set_xlabel("α (deg)")
    ax.set_ylabel("Cl")
    ax.set_title("Lift vs angle of attack")

    ax = axes[1]
    resid = df.cl - 2 * np.pi * np.deg2rad(df.alpha_deg)
    sc = ax.scatter(df.alpha_deg, resid, c=df.max_camber * 100, cmap=SEQ, **DOT)
    ax.axhline(0, color=TEXT_2, lw=1, ls="--")
    fig.colorbar(sc, ax=ax, label="max camber (% chord)")
    ax.set_xlabel("α (deg)")
    ax.set_ylabel("Cl − 2πα")
    ax.set_title("What a residual model would have to learn")
    fig.savefig(out / "cl_vs_alpha.png")
    plt.close(fig)


def fig_cd_breakdown(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    sc = ax.scatter(df.reynolds / 1e6, df.cd, c=df.alpha_deg, cmap=SEQ, **DOT)
    fig.colorbar(sc, ax=ax, label="α (deg)")
    ax.set_xlabel("Re (millions)")
    ax.set_ylabel("Cd")
    ax.set_title("Drag vs Reynolds number")

    ax = axes[1]
    sc = ax.scatter(df.alpha_deg, df.cd_viscous / df.cd, c=df.thickness, cmap=SEQ, **DOT)
    fig.colorbar(sc, ax=ax, label="thickness (% chord)")
    ax.set_xlabel("α (deg)")
    ax.set_ylabel("viscous share of Cd")
    ax.set_ylim(0, 1)
    ax.set_title("How much of the drag is skin friction")
    fig.savefig(out / "cd_breakdown.png")
    plt.close(fig)


def fig_distributions(df: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    axes[0].hist(df.cl, bins=40, color=BLUE, edgecolor="white", lw=0.5)
    axes[0].axvspan(-0.05, 0.05, color=ORANGE, alpha=0.25, lw=0)
    n0 = int((df.cl.abs() < 0.05).sum())
    axes[0].set_title(f"Lift (shaded: |Cl| < 0.05, {n0} sims)", loc="left")
    axes[1].set_title("Drag", loc="left")
    axes[0].set_xlabel("Cl")
    axes[1].hist(df.cd, bins=40, color=BLUE, edgecolor="white", lw=0.5)
    axes[1].set_xlabel("Cd")
    for ax in axes:
        ax.set_ylabel("simulations")
    fig.savefig(out / "distributions.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("figures/exploration"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = load_scalars(args.data)
    df["max_camber"] = df.apply(max_camber, axis=1)
    surf = SurfaceData.from_dir(args.data)

    fig_split_coverage(df, args.out)
    fig_airfoil_shapes(df, surf, args.out)
    fig_cp_examples(df, surf, args.out)
    fig_cl_vs_alpha(df, args.out)
    fig_cd_breakdown(df, args.out)
    fig_distributions(df, args.out)
    print(f"Wrote figures to {args.out}")


if __name__ == "__main__":
    main()
