"""Sweep and evaluate the surface-pressure (Cp) MLP on every configured task/split.

Usage:
    python src/train_cp.py --config configs/cp.yaml --data data/processed --out results/cp

For each run (task + validation strategy):
  1. resample every airfoil's Cp to fixed cosine stations (src/cp.py);
  2. train every grid config on train (fixed epochs, cosine LR decay) and score it on val
     by mean absolute Cp error;
  3. retrain the best config on train + val with the same recipe;
  4. score it once on the official test set, including the physics check: integrate the
     predicted Cp to pressure lift and compare with the same integral of the true Cp.

Writes summary.csv, selection.csv and one predictions_<task>_<val>.npz per run, and logs
every config to MLflow (experiment 'cp').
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
from cp import build_cp_dataset, cl_from_cp, cp_metrics
from data import SurfaceData, add_geometric_features, load_scalars, make_split
from models import expand_grid


def _fit(params, training, X, Y, seed):
    import torch

    torch.set_num_threads(1)
    from mlp import MLPRegressor

    m = MLPRegressor(**params, **training, seed=seed)
    t0 = time.perf_counter()
    m.fit(X, Y)
    return m, time.perf_counter() - t0


def _train_one(params, training, X_tr, Y_tr, X_va, seed):
    m, fit_s = _fit(params, training, X_tr, Y_tr, seed)
    return m.predict(X_va), fit_s


def sweep_and_evaluate(grid, training, d, seed=0, refit=True, n_jobs=1):
    """``d`` holds X_*/Y_* arrays and resampled geometry ds_* plus alpha_* for tr, va, te."""
    settings = expand_grid(grid)
    out = Parallel(n_jobs=n_jobs)(
        delayed(_train_one)(p, training, d["X_tr"], d["Y_tr"], d["X_va"], seed) for p in settings)
    sweep = []
    for p, (pred, fit_s) in zip(settings, out):
        sweep.append({"params": p, "val_cp_mae": float(np.abs(pred - d["Y_va"]).mean()), "fit_s": fit_s,
                      "pred_va": pred})
    best = min(sweep, key=lambda r: r["val_cp_mae"])

    cl_true_va = cl_from_cp(d["ds_va"], d["Y_va"], d["alpha_va"])
    val = cp_metrics(d["Y_va"], best["pred_va"], cl_true_va, cl_from_cp(d["ds_va"], best["pred_va"], d["alpha_va"]))

    if refit:
        X_fit, Y_fit = np.concatenate([d["X_tr"], d["X_va"]]), np.concatenate([d["Y_tr"], d["Y_va"]])
    else:
        X_fit, Y_fit = d["X_tr"], d["Y_tr"]
    m, fit_s = _fit(best["params"], training, X_fit, Y_fit, seed)
    t0 = time.perf_counter()
    pred_te = m.predict(d["X_te"])
    predict_s = time.perf_counter() - t0

    cl_true_te = cl_from_cp(d["ds_te"], d["Y_te"], d["alpha_te"])
    cl_pred_te = cl_from_cp(d["ds_te"], pred_te, d["alpha_te"])
    return {"params": best["params"], "val": val, "test": cp_metrics(d["Y_te"], pred_te, cl_true_te, cl_pred_te),
            "fit_s": fit_s, "predict_us_per_query": 1e6 * predict_s / len(d["X_te"]),
            "pred_te": pred_te, "cl_from_cp_te": cl_pred_te, "sweep": sweep}


def run(config: dict, df: pd.DataFrame, surfaces: SurfaceData, out: Path, n_jobs: int = 1):
    features, n = config["features"], config["n_points"]
    summary, selection, children = [], [], []
    for r in config["runs"]:
        split = make_split(df, r["task"], r["val_strategy"], config["val_fraction"], config["seed"])
        frames = dict(zip(("tr", "va", "te"), split.frames(df)))
        print(split.summary(), flush=True)
        d = {}
        for k, f in frames.items():
            ds = build_cp_dataset(f["name"], surfaces, n)
            d[f"X_{k}"], d[f"Y_{k}"], d[f"ds_{k}"] = f[features].to_numpy(float), ds["cp"], ds
            d[f"alpha_{k}"] = f["alpha_deg"].to_numpy(float)
        t0 = time.perf_counter()
        res = sweep_and_evaluate(config["grid"], config["training"], d, config["seed"],
                                 config["refit_on_train_plus_val"], n_jobs)
        key = {"task": r["task"], "val_strategy": r["val_strategy"], "target": "cp", "model": "mlp_cp"}
        summary.append({**key, "params": json.dumps(res["params"]),
                        **{f"val_{k}": v for k, v in res["val"].items()},
                        **{f"test_{k}": v for k, v in res["test"].items()},
                        "fit_s": res["fit_s"], "predict_us_per_query": res["predict_us_per_query"]})
        te = frames["te"]
        np.savez_compressed(out / f"predictions_{r['task']}_{r['val_strategy']}.npz",
                            names=te["name"].to_numpy(dtype=str), x=d["ds_te"]["x"],
                            y_upper=d["ds_te"]["y_upper"], y_lower=d["ds_te"]["y_lower"],
                            cp_true=d["Y_te"], cp_pred=res["pred_te"], cl_from_cp_pred=res["cl_from_cp_te"])
        for s in res["sweep"]:
            selection.append({**key, "params": json.dumps(s["params"]), "val_cp_mae": s["val_cp_mae"], "fit_s": s["fit_s"]})
            children.append({
                "name": f"{r['task']}/{r['val_strategy']}/cp/" + "_".join(f"{k}{v}" for k, v in s["params"].items()),
                "params": {**key, **{f"hp_{k}": v for k, v in s["params"].items()}},
                "metrics": {"val_cp_mae": s["val_cp_mae"], "fit_s": s["fit_s"]},
                "tags": {"kind": "cp_sweep_config", "selected": str(s["params"] == res["params"])},
            })
        children.append({
            "name": f"{r['task']}/{r['val_strategy']}/cp/FINAL",
            "params": {**key, **{f"hp_{k}": v for k, v in res["params"].items()},
                       "refit_on_train_plus_val": config["refit_on_train_plus_val"], "n_points": n},
            "metrics": {**{f"val_{k}": v for k, v in res["val"].items()},
                        **{f"test_{k}": v for k, v in res["test"].items()},
                        "fit_s": res["fit_s"], "predict_us_per_query": res["predict_us_per_query"]},
            "tags": {"kind": "cp_final"},
        })
        print(f"  best {res['params']}  val cp_mae={res['val']['cp_mae']:.4f}  test cp_mae={res['test']['cp_mae']:.4f}  "
              f"test cl_from_cp_mae={res['test']['cl_from_cp_mae']:.4f}  ({time.perf_counter() - t0:.0f}s)", flush=True)
    return pd.DataFrame(summary), pd.DataFrame(selection), children


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/cp.yaml"))
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("results/cp"))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--experiment", default="cp")
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    config = yaml.safe_load(args.config.read_text())
    df = add_geometric_features(load_scalars(args.data))
    surfaces = SurfaceData.from_dir(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    summary, selection, children = run(config, df, surfaces, args.out, args.jobs)
    summary.to_csv(args.out / "summary.csv", index=False)
    selection.to_csv(args.out / "selection.csv", index=False)
    (args.out / "config_used.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Wrote results to {args.out}")

    if not args.no_mlflow:
        tracking.init(args.experiment)
        parent_params = {"refit_on_train_plus_val": config["refit_on_train_plus_val"], "n_points": config["n_points"],
                         "val_fraction": config["val_fraction"], "seed": config["seed"],
                         "features": ",".join(config["features"]), **config["training"]}
        run_id = tracking.log_parent_with_children(args.run_name or args.out.name, config, parent_params, children,
                                                   [args.out / "summary.csv", args.out / "selection.csv"], kind="cp")
        print(f"Logged {len(children)} runs to MLflow experiment '{args.experiment}', parent run {run_id}")


if __name__ == "__main__":
    main()
