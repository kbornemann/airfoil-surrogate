"""Sweep and evaluate the MLP surrogate on every configured task/split/target.

Usage:
    python src/train_mlp.py --config configs/mlp.yaml --data data/processed --out results/mlp

For each run (task + validation strategy) and target:
  1. train every grid config on train (constant LR: early stopping on validation loss;
     cosine LR: fixed epoch budget, final weights);
  2. pick the config with the best validation score (Cl: MAE, Cd: mean relative error in Cd units);
  3. retrain it on train + val with the same recipe (if refit is on);
  4. score it once on the official test set and time training and inference.

Writes summary.csv, selection.csv and predictions.csv in the same format as
train_baselines.py (model = "mlp"), and logs every config to MLflow (experiment 'mlp').
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

import tracking  # noqa: F401  (also disables MLflow telemetry)
from data import add_geometric_features, load_scalars, make_split
from evaluate import SELECTION_METRIC, regression_metrics
from models import expand_grid

from physics import TRANSFORMS, add_physics_priors, prior_values


def _train_one(params: dict, training: dict, data: dict, transform: str, seed: int) -> dict:
    """Train one config with early stopping on val; return val predictions and stopping info."""
    import torch

    torch.set_num_threads(1)  # many small trainings run in parallel processes
    from mlp import MLPRegressor

    fwd, inv = TRANSFORMS[transform]
    m = MLPRegressor(**params, **training, seed=seed)
    t0 = time.perf_counter()
    # constant schedule: early stopping on val. cosine: fixed epochs, val only monitored.
    res = m.fit(data["X_tr"], fwd(data["y_tr"], data["p_tr"]), data["X_va"], fwd(data["y_va"], data["p_va"]))
    return {"pred_va": inv(m.predict(data["X_va"]), data["p_va"]), "best_epoch": res.best_epoch,
            "stopped_epoch": res.stopped_epoch, "best_val_loss": res.best_val_loss,
            "fit_s": time.perf_counter() - t0}


def _final_fit(params, training, data, transform, seed, refit, best_epoch):
    import torch

    torch.set_num_threads(1)
    from mlp import MLPRegressor

    fwd, inv = TRANSFORMS[transform]
    m = MLPRegressor(**params, **training, seed=seed)
    t0 = time.perf_counter()
    if refit:
        # Same recipe on train + val: the best epoch count (constant LR) or the config's own
        # epoch budget with its cosine schedule (best_epoch equals that budget).
        X = np.concatenate([data["X_tr"], data["X_va"]])
        y = np.concatenate([data["y_tr"], data["y_va"]])
        p = np.concatenate([data["p_tr"], data["p_va"]])
        m.fit(X, fwd(y, p), epochs=best_epoch)
    else:
        m.fit(data["X_tr"], fwd(data["y_tr"], data["p_tr"]), data["X_va"], fwd(data["y_va"], data["p_va"]))
    fit_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = inv(m.predict(data["X_te"]), data["p_te"])
    return pred, fit_s, time.perf_counter() - t0


def sweep_and_evaluate(grid, training, data, column, transform, seed=0, refit=True, n_jobs=1):
    data = {**{f"p_{k}": np.ones(len(data[f"y_{k}"])) for k in ("tr", "va", "te")}, **data}  # no prior given
    metric = SELECTION_METRIC[column]
    settings = expand_grid(grid)
    runs = Parallel(n_jobs=n_jobs)(
        delayed(_train_one)(p, training, data, transform, seed) for p in settings)
    for p, r in zip(settings, runs):
        r["params"] = p
        r["val"] = regression_metrics(data["y_va"], r["pred_va"])
    best = min(runs, key=lambda r: r["val"][metric])
    pred_te, fit_s, predict_s = _final_fit(best["params"], training, data, transform, seed, refit,
                                           best["best_epoch"])
    return {
        "params": best["params"], "best_epoch": best["best_epoch"], "val": best["val"],
        "test": regression_metrics(data["y_te"], pred_te),
        "fit_s": fit_s, "predict_us_per_query": 1e6 * predict_s / len(data["y_te"]),
        "pred_te": pred_te, "sweep": runs,
    }


def run(config: dict, df: pd.DataFrame, n_jobs: int = 1):
    features = config["features"]
    summary, selection, predictions, children = [], [], [], []
    for r in config["runs"]:
        split = make_split(df, r["task"], r["val_strategy"], config["val_fraction"], config["seed"])
        tr, va, te = split.frames(df)
        print(split.summary(), flush=True)
        for target in config["targets"]:
            col = target["column"]
            data = {"X_tr": tr[features].to_numpy(float), "y_tr": tr[col].to_numpy(float),
                    "X_va": va[features].to_numpy(float), "y_va": va[col].to_numpy(float),
                    "X_te": te[features].to_numpy(float), "y_te": te[col].to_numpy(float),
                    "p_tr": prior_values(tr, target), "p_va": prior_values(va, target),
                    "p_te": prior_values(te, target)}
            t0 = time.perf_counter()
            res = sweep_and_evaluate(config["grid"], config["training"], data, col, target["transform"],
                                     config["seed"], config["refit_on_train_plus_val"], n_jobs)
            key = {"task": r["task"], "val_strategy": r["val_strategy"], "target": target["name"], "model": "mlp"}
            m = SELECTION_METRIC[col]
            summary.append({**key, "params": json.dumps({**res["params"], "epochs": res["best_epoch"]}),
                            **{f"val_{k}": v for k, v in res["val"].items()},
                            **{f"test_{k}": v for k, v in res["test"].items()},
                            "fit_s": res["fit_s"], "predict_us_per_query": res["predict_us_per_query"]})
            predictions.append(pd.DataFrame({**key, "name": te["name"].to_numpy(),
                                             "y_true": data["y_te"], "y_pred": res["pred_te"]}))
            for s in res["sweep"]:
                selection.append({**key, "params": json.dumps(s["params"]), f"val_{m}": s["val"][m],
                                  "best_epoch": s["best_epoch"], "stopped_epoch": s["stopped_epoch"],
                                  "fit_s": s["fit_s"]})
                children.append({
                    "name": f"{r['task']}/{r['val_strategy']}/{target['name']}/" + "_".join(f"{k}{v}" for k, v in s["params"].items()),
                    "params": {**key, **{f"hp_{k}": v for k, v in s["params"].items()}},
                    "metrics": {**{f"val_{k}": v for k, v in s["val"].items()}, "best_epoch": s["best_epoch"],
                                "stopped_epoch": s["stopped_epoch"], "fit_s": s["fit_s"]},
                    "tags": {"kind": "mlp_sweep_config", "selected": str(s["params"] == res["params"])},
                })
            children.append({
                "name": f"{r['task']}/{r['val_strategy']}/{target['name']}/FINAL",
                "params": {**key, **{f"hp_{k}": v for k, v in res["params"].items()}, "epochs": res["best_epoch"],
                           "refit_on_train_plus_val": config["refit_on_train_plus_val"]},
                "metrics": {**{f"val_{k}": v for k, v in res["val"].items()},
                            **{f"test_{k}": v for k, v in res["test"].items()},
                            "fit_s": res["fit_s"], "predict_us_per_query": res["predict_us_per_query"]},
                "tags": {"kind": "mlp_final"},
            })
            print(f"  {target['name']:7s} best {res['params']} @ {res['best_epoch']} ep  "
                  f"val {m}={res['val'][m]:.4g}  test {m}={res['test'][m]:.4g}  "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    return pd.DataFrame(summary), pd.DataFrame(selection), pd.concat(predictions, ignore_index=True), children


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/mlp.yaml"))
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("results/mlp"))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="Parallel trainings")
    ap.add_argument("--experiment", default="mlp", help="MLflow experiment name")
    ap.add_argument("--run-name", default=None, help="MLflow parent run name (default: output folder name)")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    config = yaml.safe_load(args.config.read_text())
    df = add_physics_priors(add_geometric_features(load_scalars(args.data)))
    summary, selection, predictions, children = run(config, df, args.jobs)

    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "summary.csv", index=False)
    selection.to_csv(args.out / "selection.csv", index=False)
    predictions.to_csv(args.out / "predictions.csv", index=False)
    (args.out / "config_used.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Wrote results to {args.out}")

    if not args.no_mlflow:
        tracking.init(args.experiment)
        parent_params = {"refit_on_train_plus_val": config["refit_on_train_plus_val"],
                         "val_fraction": config["val_fraction"], "seed": config["seed"],
                         "features": ",".join(config["features"]), **config["training"]}
        run_id = tracking.log_parent_with_children(
            args.run_name or args.out.name, config, parent_params, children,
            [args.out / "summary.csv", args.out / "selection.csv"], kind="mlp")
        print(f"Logged {len(children)} runs to MLflow experiment '{args.experiment}', parent run {run_id}")


if __name__ == "__main__":
    main()
