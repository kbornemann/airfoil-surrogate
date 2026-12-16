"""Tune and evaluate the classical baselines on every configured task/split/target.

Usage:
    python src/train_baselines.py --config configs/baselines.yaml --data data/processed --out results/baselines

For each run (task + validation strategy), target and model family:
  1. train every grid setting on the train split and score it on the validation split
     (Cl by MAE, Cd by mean relative error, always in Cd units);
  2. keep the setting with the best validation score (optionally refit on train + val);
  3. score it once on the official test set and time training and inference.

Writes to --out:
  summary.csv       one row per run x target x model: chosen setting, val and test metrics, timings
  selection.csv     every grid setting tried, with its validation score
  predictions.csv   test-set predictions of every chosen model (for parity plots later)

Also logs every model run to local MLflow (experiment 'baselines'; see src/tracking.py),
unless --no-mlflow is given.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

from data import add_geometric_features, load_scalars, make_split
from evaluate import SELECTION_METRIC, regression_metrics
from models import expand_grid, make_model
import tracking  # noqa: F401  (also disables MLflow telemetry)

from physics import TRANSFORMS, add_physics_priors, prior_values


def _fit_predict(family, params, X_tr, y_tr, X_eval, transform, seed, p_tr=None, p_eval=None):
    """Fit one model in transformed target space and predict in original units."""
    fwd, inv = TRANSFORMS[transform]
    model = make_model(family, params, n_features=X_tr.shape[1], seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # GP optimizer convergence chatter
        t0 = time.perf_counter()
        model.fit(X_tr, fwd(y_tr, p_tr))
        fit_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = inv(model.predict(X_eval), p_eval)
        predict_s = time.perf_counter() - t0
    return pred, fit_s, predict_s


def select_and_evaluate(family, grid, data, column, transform, seed=0, refit=False, n_jobs=1):
    """Grid search on val, then one test evaluation. ``data`` holds X/y for tr, va, te."""
    data = {**{f"p_{k}": np.ones(len(data[f"y_{k}"])) for k in ("tr", "va", "te")}, **data}  # no prior given
    metric = SELECTION_METRIC[column]
    settings = expand_grid(grid)
    val_runs = Parallel(n_jobs=n_jobs)(
        delayed(_fit_predict)(family, p, data["X_tr"], data["y_tr"], data["X_va"], transform, seed,
                              data["p_tr"], data["p_va"])
        for p in settings)
    val_scores = [regression_metrics(data["y_va"], pred)[metric] for pred, _, _ in val_runs]
    best = int(np.nanargmin(val_scores))
    params = settings[best]
    val_metrics = regression_metrics(data["y_va"], val_runs[best][0])

    if refit:
        X_fit = np.concatenate([data["X_tr"], data["X_va"]])
        y_fit = np.concatenate([data["y_tr"], data["y_va"]])
        p_fit = np.concatenate([data["p_tr"], data["p_va"]])
    else:
        X_fit, y_fit, p_fit = data["X_tr"], data["y_tr"], data["p_tr"]
    pred_te, fit_s, predict_s = _fit_predict(family, params, X_fit, y_fit, data["X_te"], transform, seed,
                                             p_fit, data["p_te"])

    selection = [{"params": json.dumps(p), "val_" + metric: s} for p, s in zip(settings, val_scores)]
    return {
        "params": params,
        "val": val_metrics,
        "test": regression_metrics(data["y_te"], pred_te),
        "fit_s": fit_s,
        "predict_us_per_query": 1e6 * predict_s / len(data["y_te"]),
        "pred_te": pred_te,
        "selection": selection,
    }


def run(config: dict, df: pd.DataFrame, n_jobs: int = 1) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    features = config["features"]
    summary, selection, predictions = [], [], []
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
            if target.get("prior"):
                # The formula on its own, no fitting: how much is left for the model to learn.
                inv = TRANSFORMS[target["transform"]][1]
                key = {"task": r["task"], "val_strategy": r["val_strategy"], "target": target["name"],
                       "model": "physics_only"}
                pv, pt = inv(0.0, data["p_va"]), inv(0.0, data["p_te"])
                summary.append({**key, "params": json.dumps({"prior": target["prior"]}),
                                **{f"val_{k}": v for k, v in regression_metrics(data["y_va"], pv).items()},
                                **{f"test_{k}": v for k, v in regression_metrics(data["y_te"], pt).items()},
                                "fit_s": 0.0, "predict_us_per_query": np.nan})
                predictions.append(pd.DataFrame({**key, "name": te["name"].to_numpy(),
                                                 "y_true": data["y_te"], "y_pred": pt}))
            for family, grid in config["models"].items():
                t0 = time.perf_counter()
                res = select_and_evaluate(family, grid, data, col, target["transform"],
                                          config["seed"], config["refit_on_train_plus_val"], n_jobs)
                key = {"task": r["task"], "val_strategy": r["val_strategy"], "target": target["name"], "model": family}
                summary.append({**key, "params": json.dumps(res["params"]),
                                **{f"val_{k}": v for k, v in res["val"].items()},
                                **{f"test_{k}": v for k, v in res["test"].items()},
                                "fit_s": res["fit_s"], "predict_us_per_query": res["predict_us_per_query"]})
                selection += [{**key, **s} for s in res["selection"]]
                predictions.append(pd.DataFrame({**key, "name": te["name"].to_numpy(),
                                                 "y_true": data["y_te"], "y_pred": res["pred_te"]}))
                m = SELECTION_METRIC[col]
                print(f"  {target['name']:7s} {family:10s} val {m}={res['val'][m]:.4g}  "
                      f"test {m}={res['test'][m]:.4g}  ({time.perf_counter() - t0:.0f}s)", flush=True)
    return pd.DataFrame(summary), pd.DataFrame(selection), pd.concat(predictions, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/baselines.yaml"))
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("results/baselines"))
    ap.add_argument("--jobs", type=int, default=8, help="Parallel grid fits")
    ap.add_argument("--experiment", default="baselines", help="MLflow experiment name")
    ap.add_argument("--run-name", default=None, help="MLflow parent run name (default: output folder name)")
    ap.add_argument("--no-mlflow", action="store_true", help="Skip MLflow logging")
    args = ap.parse_args()

    config = yaml.safe_load(args.config.read_text())
    df = add_physics_priors(add_geometric_features(load_scalars(args.data)))
    summary, selection, predictions = run(config, df, args.jobs)

    args.out.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.out / "summary.csv", index=False)
    selection.to_csv(args.out / "selection.csv", index=False)
    predictions.to_csv(args.out / "predictions.csv", index=False)
    (args.out / "config_used.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Wrote results to {args.out}")

    if not args.no_mlflow:
        tracking.init(args.experiment)
        run_id = tracking.log_baseline_summary(summary, config, args.run_name or args.out.name,
                                               [args.out / "summary.csv", args.out / "selection.csv"])
        print(f"Logged to MLflow experiment '{args.experiment}', parent run {run_id}")


if __name__ == "__main__":
    main()
