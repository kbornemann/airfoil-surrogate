"""Fully connected network (MLP) surrogate, trained with PyTorch on CPU.

Inputs and the target are standardized with statistics from the data the model is
trained on; predictions are returned in the target's original units.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from data import Standardizer


def build_mlp(n_in: int, width: int, depth: int, n_out: int = 1) -> nn.Sequential:
    """``depth`` hidden layers of ``width`` units with SiLU, then a linear layer with ``n_out`` outputs."""
    layers: list[nn.Module] = []
    d = n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.SiLU()]
        d = width
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


class GlobalStandardizer(Standardizer):
    """Per-column mean, but ONE scale for all columns (std of all centred values).

    Keeps the loss weighting of the original units: with MSE, an error of 0.1 in Cp
    counts the same at every surface point.
    """

    def fit(self, x):
        super().fit(x)
        x = np.asarray(x, dtype=float)
        s = float((x - self.mean_).std())
        self.scale_ = np.full_like(self.mean_, s if s > 0 else 1.0)
        return self


@dataclass
class TrainResult:
    best_epoch: int            # epochs trained when validation loss was lowest (1-based)
    stopped_epoch: int         # epochs actually run
    best_val_loss: float       # MSE in standardized target units
    history: list[float] = field(default_factory=list)  # validation loss per epoch


class MLPRegressor:
    """sklearn-style wrapper: fit(X, y, ...) and predict(X).

    schedule="constant": constant learning rate. With validation data and no ``epochs``:
        early stopping on validation loss, best weights restored. With ``epochs``: exactly that many.
    schedule="cosine": always exactly ``epochs`` epochs, learning rate decaying from ``lr`` to 0
        along a cosine (stepped once per epoch); the final weights are kept. Validation data,
        if given, is only monitored (loss history), never used to stop or pick weights.
    """

    def __init__(self, width: int, depth: int, lr: float, weight_decay: float, batch_size: int = 64,
                 max_epochs: int = 3000, patience: int = 200, seed: int = 0,
                 schedule: str = "constant", epochs: int | None = None, y_scaling: str = "per_column"):
        self.width, self.depth = width, depth
        self.lr, self.weight_decay = lr, weight_decay
        self.batch_size, self.max_epochs, self.patience = batch_size, max_epochs, patience
        self.seed = seed
        self.schedule, self.epochs = schedule, epochs
        self.y_scaling = y_scaling  # "per_column" or "global" (see GlobalStandardizer); same for 1 output

    def fit(self, X, y, X_val=None, y_val=None, epochs: int | None = None) -> TrainResult:
        """Train; see the class docstring for how ``schedule``, ``epochs`` and validation data interact."""
        epochs = epochs if epochs is not None else self.epochs
        if self.schedule == "cosine":
            if epochs is None:
                raise ValueError("schedule='cosine' needs a fixed number of epochs")
            early_stopping = False
        elif self.schedule == "constant":
            if (X_val is None) == (epochs is None):
                raise ValueError("Give either validation data (early stopping) or a fixed number of epochs")
            early_stopping = epochs is None
        else:
            raise ValueError(f"Unknown schedule {self.schedule!r}")
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)

        def as_2d(a):
            a = np.asarray(a, float)
            return a.reshape(-1, 1) if a.ndim == 1 else a

        Y = as_2d(y)
        self.n_out_ = Y.shape[1]
        self.x_scaler_ = Standardizer().fit(X)
        scaler = {"per_column": Standardizer, "global": GlobalStandardizer}[self.y_scaling]
        self.y_scaler_ = scaler().fit(Y)
        xt = torch.tensor(self.x_scaler_.transform(X), dtype=torch.float32)
        yt = torch.tensor(self.y_scaler_.transform(Y), dtype=torch.float32)
        if X_val is not None:
            xv = torch.tensor(self.x_scaler_.transform(X_val), dtype=torch.float32)
            yv = torch.tensor(self.y_scaler_.transform(as_2d(y_val)), dtype=torch.float32)

        self.model_ = build_mlp(xt.shape[1], self.width, self.depth, self.n_out_)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=0.0)
                 if self.schedule == "cosine" else None)
        self.optimizer_ = opt
        loss_fn = nn.MSELoss()
        n = len(xt)
        n_epochs = epochs if epochs is not None else self.max_epochs

        best = (np.inf, 0, None)
        history: list[float] = []
        epoch = 0
        for epoch in range(1, n_epochs + 1):
            self.model_.train()
            perm = torch.from_numpy(rng.permutation(n))
            for i in range(0, n, self.batch_size):
                idx = perm[i:i + self.batch_size]
                opt.zero_grad()
                loss_fn(self.model_(xt[idx]), yt[idx]).backward()
                opt.step()
            if sched is not None:
                sched.step()
            if X_val is None:
                continue
            self.model_.eval()
            with torch.no_grad():
                v = float(loss_fn(self.model_(xv), yv))
            history.append(v)
            if not early_stopping:
                continue
            if v < best[0]:
                best = (v, epoch, copy.deepcopy(self.model_.state_dict()))
            elif epoch - best[1] >= self.patience:
                break

        if not early_stopping:
            final = history[-1] if history else float("nan")
            return TrainResult(best_epoch=n_epochs, stopped_epoch=n_epochs, best_val_loss=final, history=history)
        self.model_.load_state_dict(best[2])
        return TrainResult(best_epoch=best[1], stopped_epoch=epoch, best_val_loss=best[0], history=history)

    def predict(self, X) -> np.ndarray:
        self.model_.eval()
        with torch.no_grad():
            z = self.model_(torch.tensor(self.x_scaler_.transform(X), dtype=torch.float32)).numpy()
        out = self.y_scaler_.inverse_transform(z)
        return out.ravel() if self.n_out_ == 1 else out
