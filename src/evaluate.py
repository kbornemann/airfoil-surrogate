"""Metrics. Tail errors (95th percentile) are reported next to means on purpose."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Absolute and relative errors (mean and 95th percentile) plus Spearman rank correlation.

    Relative error is |pred - true| / |true|. It is meaningful for Cd (always > 0) but
    explodes for Cl near zero, so Cl should be judged on the absolute errors.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    abs_err = np.abs(y_pred - y_true)
    rel_err = abs_err / np.abs(y_true)
    return {
        "mae": float(abs_err.mean()),
        "p95_abs": float(np.percentile(abs_err, 95)),
        "mean_rel": float(rel_err.mean()),
        "p95_rel": float(np.percentile(rel_err, 95)),
        "spearman": float(spearmanr(y_true, y_pred).statistic),
    }


# The metric used to pick hyperparameters on the validation set, per target column.
SELECTION_METRIC = {"cl": "mae", "cd": "mean_rel"}
