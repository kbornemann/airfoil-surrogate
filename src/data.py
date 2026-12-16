"""Loading the extracted AirfRANS tables, train/val/test splits, and normalization.

Inputs are the files written by ``src/extract.py`` (``scalars.csv`` and ``surface.npz``).

Splits
------
The test set is always the official AirfRANS test set for the task and is never
touched by anything here. Validation is carved out of the official training set:

* ``val_strategy="random"``: a random ``val_fraction`` of the training set.
* ``val_strategy="edge"`` (``reynolds`` and ``aoa`` tasks only): the ``val_fraction``
  of training simulations with the most extreme Re (or alpha), half from the low end
  and half from the high end. This mimics the extrapolation test inside the training
  range, so hyperparameters can be tuned for extrapolation rather than interpolation.

The ``scarce`` task uses the ``full`` test set, as in ``airfrans.dataset.load``.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

TASKS = ("full", "scarce", "reynolds", "aoa")
GEOMETRIC_FEATURES = ("thickness", "max_camber", "camber_pos", "alpha_deg", "reynolds")
VAL_FRACTION = 0.10  # chosen 2026-12-09
EDGE_VARIABLE = {"reynolds": "reynolds", "aoa": "alpha_deg"}

ValStrategy = Literal["random", "edge"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_scalars(processed_dir: str | Path) -> pd.DataFrame:
    """One row per simulation: inputs, force coefficients and official split flags."""
    df = pd.read_csv(Path(processed_dir) / "scalars.csv")
    if df["name"].duplicated().any():
        raise ValueError("Duplicate simulation names in scalars.csv")
    return df


class SurfaceData:
    """Ragged per-simulation surface arrays from ``surface.npz``.

    ``surfaces[name]`` returns an (n_nodes, 3) array of x, y, Cp, ordered
    trailing edge -> upper surface -> leading edge -> lower surface.
    """

    def __init__(self, path: str | Path):
        z = np.load(Path(path))
        self.names = [str(n) for n in z["names"]]
        self._index = {n: i for i, n in enumerate(self.names)}
        self._offsets = z["offsets"]
        self._xyc = np.stack([z["x"], z["y"], z["cp"]], axis=1)

    @classmethod
    def from_dir(cls, processed_dir: str | Path) -> "SurfaceData":
        return cls(Path(processed_dir) / "surface.npz")

    def __len__(self) -> int:
        return len(self.names)

    def __contains__(self, name: str) -> bool:
        return name in self._index

    def __getitem__(self, name: str) -> np.ndarray:
        i = self._index[name]
        return self._xyc[self._offsets[i]:self._offsets[i + 1]]


# ---------------------------------------------------------------------------
# Geometric features
# ---------------------------------------------------------------------------

def camber_stats(row: pd.Series, n: int = 1001) -> tuple[float, float]:
    """(max camber as fraction of chord, its chordwise position x/c) from the NACA camber line.

    Works the same for both families. Symmetric airfoils get (0, 0); this includes the
    4-digit airfoils with P = 0, whose M parameter has no effect on the shape.
    """
    from airfrans.naca_generator import camber_line

    x = np.linspace(0, 1, n)
    if row.naca_family == 4:
        params = [row.naca4_m, row.naca4_p]
    else:
        params = [row.naca5_l, row.naca5_p, row.naca5_q]
    yc = np.abs(camber_line(np.array(params, dtype=float), x)[0])
    i = int(np.argmax(yc))
    return (float(yc[i]), float(x[i])) if yc[i] > 1e-6 else (0.0, 0.0)


def add_geometric_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with ``max_camber`` and ``camber_pos`` columns added."""
    out = df.copy()
    stats = np.array([camber_stats(r) for r in out.itertuples(index=False)])
    out["max_camber"], out["camber_pos"] = stats[:, 0], stats[:, 1]
    return out


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Split:
    """Simulation names in each partition, plus how they were made."""
    task: str
    val_strategy: str
    val_fraction: float
    seed: int
    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]

    def frames(self, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Rows of ``df`` for train, val and test, in the order stored in the split."""
        by_name = df.set_index("name")
        return tuple(by_name.loc[list(part)].reset_index() for part in (self.train, self.val, self.test))

    def summary(self) -> str:
        return (f"task={self.task} val={self.val_strategy} ({self.val_fraction:.0%}, seed={self.seed}): "
                f"train {len(self.train)}, val {len(self.val)}, test {len(self.test)}")


def make_split(
    df: pd.DataFrame,
    task: str,
    val_strategy: ValStrategy = "random",
    val_fraction: float = VAL_FRACTION,
    seed: int = 0,
) -> Split:
    """Split the official training set of ``task`` into train/val; test is the official test set."""
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}, got {task!r}")
    if not 0 < val_fraction < 1:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")

    pool = df[df[f"{task}_train"].astype(bool)]
    test_col = "full_test" if task == "scarce" else f"{task}_test"
    test = df[df[test_col].astype(bool)]
    if set(pool["name"]) & set(test["name"]):
        raise ValueError(f"Official {task} train and {test_col} sets overlap")

    n_val = int(round(val_fraction * len(pool)))
    if n_val == 0 or n_val == len(pool):
        raise ValueError(f"val_fraction={val_fraction} leaves an empty train or val set ({len(pool)} sims)")

    if val_strategy == "random":
        rng = np.random.default_rng(seed)
        val_mask = np.zeros(len(pool), dtype=bool)
        val_mask[rng.choice(len(pool), size=n_val, replace=False)] = True
    elif val_strategy == "edge":
        if task not in EDGE_VARIABLE:
            raise ValueError(f"val_strategy='edge' only applies to {tuple(EDGE_VARIABLE)}, not {task!r}")
        values = pool[EDGE_VARIABLE[task]].to_numpy()
        # Stable sort on the value, with a seeded random tie-break.
        tiebreak = np.random.default_rng(seed).permutation(len(pool))
        ranked = np.lexsort((tiebreak, values))
        n_low = n_val // 2
        val_idx = np.concatenate([ranked[:n_low], ranked[len(ranked) - (n_val - n_low):]])
        val_mask = np.zeros(len(pool), dtype=bool)
        val_mask[val_idx] = True
    else:
        raise ValueError(f"val_strategy must be 'random' or 'edge', got {val_strategy!r}")

    names = pool["name"].to_numpy()
    return Split(
        task=task, val_strategy=val_strategy, val_fraction=val_fraction, seed=seed,
        train=tuple(names[~val_mask]), val=tuple(names[val_mask]), test=tuple(test["name"]),
    )


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

class Standardizer:
    """Per-column z-score, fitted on the training set only.

    Constant columns get scale 1, so they map to 0 instead of dividing by zero.
    """

    def __init__(self) -> None:
        self.mean_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "Standardizer":
        x = np.asarray(x, dtype=float)
        if np.isnan(x).any():
            raise ValueError("Standardizer.fit got NaNs; choose or encode the feature columns first")
        self.mean_ = x.mean(axis=0)
        std = x.std(axis=0)
        self.scale_ = np.where(std > 0, std, 1.0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return (np.asarray(x, dtype=float) - self.mean_) / self.scale_

    def inverse_transform(self, z: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return np.asarray(z, dtype=float) * self.scale_ + self.mean_

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)

    def _check_fitted(self) -> None:
        if self.mean_ is None:
            raise RuntimeError("Standardizer is not fitted")
