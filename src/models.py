"""Model factories. Every model is an sklearn estimator taking raw feature arrays."""
from __future__ import annotations

import itertools

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, Matern, WhiteKernel
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

BASELINE_FAMILIES = ("poly_ridge", "gp", "gp_capped", "gp_linear", "gbt")


def gp_kernel(kind: str, n_features: int, variance_cap: float = 1e3):
    """Signal variance x (RBF | Matern-5/2 with one length scale per feature) + small noise.

    Targets are standardized (normalize_y=True), so the signal variance is in units of the
    target's own variance; ``variance_cap`` is its upper bound.
    """
    ls = np.ones(n_features)
    if kind == "rbf":
        base = RBF(length_scale=ls, length_scale_bounds=(1e-2, 1e3))
    elif kind == "matern52":
        base = Matern(length_scale=ls, length_scale_bounds=(1e-2, 1e3), nu=2.5)
    else:
        raise ValueError(f"Unknown GP kernel {kind!r}")
    return ConstantKernel(min(1.0, variance_cap), (1e-3, variance_cap)) * base + WhiteKernel(1e-5, (1e-10, 1e-1))


def _gp(kernel, seed):
    return GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2, random_state=seed)


class LinearPlusGP(RegressorMixin, BaseEstimator):
    """Ordinary least-squares linear trend, plus a GP fitted to its residuals.

    Far from the training data the GP part fades to zero, so predictions fall back to the
    linear trend instead of whatever shape the GP had near the data edge.
    """

    def __init__(self, kernel: str = "rbf", seed: int = 0):
        self.kernel = kernel
        self.seed = seed

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        self.linear_ = LinearRegression().fit(X, y)
        self.gp_ = _gp(gp_kernel(self.kernel, X.shape[1]), self.seed).fit(X, y - self.linear_.predict(X))
        return self

    def predict(self, X, return_std: bool = False):
        """With ``return_std``, the std comes from the GP part only (the linear trend's own
        fitting uncertainty is ignored; it is small with hundreds of training cases)."""
        X = np.asarray(X, float)
        if return_std:
            mu, std = self.gp_.predict(X, return_std=True)
            return self.linear_.predict(X) + mu, std
        return self.linear_.predict(X) + self.gp_.predict(X)


def make_model(family: str, params: dict, n_features: int, seed: int = 0) -> Pipeline:
    """Build one untrained model.

    poly_ridge: standardize -> polynomial features -> standardize -> ridge.
                Degree 1 is plain (regularized) linear regression.
    gp:         standardize -> GP with one length scale per feature (ARD) plus a small
                noise term for numerical stability; kernel hyperparameters are fitted
                by maximizing the marginal likelihood. Signal variance capped at 1000.
    gp_capped:  same, with a lower cap on the signal variance (a hyperparameter).
    gp_linear:  standardize -> linear least-squares trend + GP on its residuals.
    gbt:        histogram gradient boosting with early stopping on an internal 10%
                hold-out of the training data. Trees need no input scaling.
    """
    if family == "poly_ridge":
        return make_pipeline(
            StandardScaler(),
            PolynomialFeatures(degree=params["degree"], include_bias=False),
            StandardScaler(),
            Ridge(alpha=params["alpha"]),
        )
    if family == "gp":
        return make_pipeline(StandardScaler(), _gp(gp_kernel(params["kernel"], n_features), seed))
    if family == "gp_capped":
        kernel = gp_kernel(params["kernel"], n_features, variance_cap=params["variance_cap"])
        return make_pipeline(StandardScaler(), _gp(kernel, seed))
    if family == "gp_linear":
        return make_pipeline(StandardScaler(), LinearPlusGP(kernel=params["kernel"], seed=seed))
    if family == "gbt":
        return make_pipeline(HistGradientBoostingRegressor(
            learning_rate=params["learning_rate"], max_leaf_nodes=params["max_leaf_nodes"],
            max_iter=5000, early_stopping=True, validation_fraction=0.1, n_iter_no_change=50,
            random_state=seed,
        ))
    raise ValueError(f"Unknown model family {family!r}")


def expand_grid(grid: dict[str, list]) -> list[dict]:
    """{'a': [1, 2], 'b': [3]} -> [{'a': 1, 'b': 3}, {'a': 2, 'b': 3}]."""
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]
