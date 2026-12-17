"""Cost accounting: when does a surrogate pay off compared with running CFD?

Usage (one CPU core for every library, so timings are comparable):
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python src/cost.py --out results/cost

CFD cost (AirfRANS paper, Bonnet et al. 2022, Table 4): ~25 min per simulation on 16 cores of an
AMD Ryzen Threadripper 3960X (meshes of 250k-300k cells). We use 25 min wall clock = 400 core-minutes.

Counted against the surrogate (agreed 2026-12-17): only the CFD runs that make its training data.
Training and prediction are benchmarked and reported, but not added to the break-even, because
they are negligible next to the CFD runs.

Benchmark, per model (settings already selected on the given task, residual targets for the
scalar models): one final training on train + val, then prediction on the test set as one batch
and one query at a time (median over queries).

Writes benchmark.csv and break_even.csv.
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

from cp import build_cp_dataset
from data import SurfaceData, add_geometric_features, load_scalars, make_split
from models import make_model
from physics import TRANSFORMS, add_physics_priors, prior_values

CFD_MINUTES = 25.0          # per simulation, wall clock on 16 cores (AirfRANS paper, Table 4)
CFD_CORES = 16
SCALAR_MODELS = ["poly_ridge", "gp", "gp_capped", "gp_linear", "gbt"]
TARGETS = [{"name": "cl_res_camber", "column": "cl", "transform": "minus_prior", "prior": "cl_thin_camber"},
           {"name": "log_cd_res_fp", "column": "cd", "transform": "log_ratio", "prior": "cd_flat_plate"}]
N_SINGLE = 200              # single-query timings per model (median reported)
ENSEMBLE_SIZE = 5


def _time_predict(predict, X) -> tuple[float, float]:
    """(seconds for one batch call on X, median seconds for single-row calls)."""
    predict(X[:2])  # warm-up
    t0 = time.perf_counter()
    predict(X)
    batch = time.perf_counter() - t0
    singles = []
    for i in range(min(N_SINGLE, len(X))):
        t0 = time.perf_counter()
        predict(X[i:i + 1])
        singles.append(time.perf_counter() - t0)
    return batch, float(np.median(singles))


def _mlp(params: dict, training: dict, seed: int = 0):
    from mlp import MLPRegressor

    p = dict(params)
    epochs = p.pop("epochs")
    return MLPRegressor(**p, **training, seed=seed), epochs


def benchmark(config: dict, df: pd.DataFrame, surfaces: SurfaceData, task: str) -> pd.DataFrame:
    import torch

    torch.set_num_threads(1)
    split = make_split(df, task, "random", config["val_fraction"], config["seed"])
    tr, va, te = split.frames(df)
    fit = pd.concat([tr, va], ignore_index=True)
    feats = config["features"]
    X, Xt = fit[feats].to_numpy(float), te[feats].to_numpy(float)
    base = pd.read_csv("results/residual_baselines/summary.csv")
    mlp_sel = pd.read_csv("results/residual_mlp/summary.csv")
    rows = []

    for t in TARGETS:
        fwd = TRANSFORMS[t["transform"]][0]
        z = fwd(fit[t["column"]].to_numpy(float), prior_values(fit, t))
        for fam in SCALAR_MODELS:
            r = base[(base.task == task) & (base.val_strategy == "random") & (base.target == t["name"]) & (base.model == fam)]
            params = json.loads(r.params.iloc[0])
            model = make_model(fam, params, n_features=X.shape[1], seed=config["seed"])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                t0 = time.perf_counter()
                model.fit(X, z)
                fit_s = time.perf_counter() - t0
                batch, single = _time_predict(model.predict, Xt)
            rows.append({"model": fam, "target": t["name"], "fit_s": fit_s, "batch_s": batch, "n_batch": len(Xt),
                         "single_query_s": single, "params": json.dumps(params)})
            print(f"  {t['name']:13s} {fam:10s} fit {fit_s:7.2f}s  batch {1e6 * batch / len(Xt):8.1f} µs/case  "
                  f"single {1e6 * single:8.1f} µs", flush=True)

        r = mlp_sel[(mlp_sel.task == task) & (mlp_sel.val_strategy == "random") & (mlp_sel.target == t["name"])]
        params = json.loads(r.params.iloc[0])
        model, epochs = _mlp(params, {"batch_size": 64, "schedule": "cosine"}, config["seed"])
        t0 = time.perf_counter()
        model.fit(X, z, epochs=epochs)
        fit_s = time.perf_counter() - t0
        batch, single = _time_predict(model.predict, Xt)
        for name, k in (("mlp", 1), ("mlp_ensemble", ENSEMBLE_SIZE)):
            # The ensemble is k independent networks of the same size: k times the training and prediction.
            rows.append({"model": name, "target": t["name"], "fit_s": k * fit_s, "batch_s": k * batch,
                         "n_batch": len(Xt), "single_query_s": k * single, "params": json.dumps(params)})
        print(f"  {t['name']:13s} mlp        fit {fit_s:7.2f}s  batch {1e6 * batch / len(Xt):8.1f} µs/case  "
              f"single {1e6 * single:8.1f} µs", flush=True)

    # Cp network: 256 outputs per case.
    cp_sel = pd.read_csv("results/cp/summary.csv")
    params = json.loads(cp_sel[(cp_sel.task == task) & (cp_sel.val_strategy == "random")].params.iloc[0])
    cp_cfg = yaml.safe_load(Path("configs/cp.yaml").read_text())
    Y = build_cp_dataset(fit["name"], surfaces, cp_cfg["n_points"])["cp"]
    model, epochs = _mlp(params, cp_cfg["training"], config["seed"])
    t0 = time.perf_counter()
    model.fit(X, Y, epochs=epochs)
    fit_s = time.perf_counter() - t0
    batch, single = _time_predict(model.predict, Xt)
    rows.append({"model": "mlp_cp", "target": "cp", "fit_s": fit_s, "batch_s": batch, "n_batch": len(Xt),
                 "single_query_s": single, "params": json.dumps(params)})
    print(f"  cp            mlp_cp     fit {fit_s:7.2f}s  batch {1e6 * batch / len(Xt):8.1f} µs/case  "
          f"single {1e6 * single:8.1f} µs", flush=True)
    out = pd.DataFrame(rows)
    out["batch_us_per_case"] = 1e6 * out.batch_s / out.n_batch
    out["single_query_us"] = 1e6 * out.single_query_s
    out["task"] = task
    return out


def break_even(df: pd.DataFrame) -> pd.DataFrame:
    """Data-generation cost of each training set, and the number of CFD runs it replaces to pay off."""
    rows = []
    for task, col in (("full", "full_train"), ("scarce", "scarce_train")):
        n = int(df[col].sum())
        rows.append({"task": task, "n_training_sims": n, "data_wall_hours": n * CFD_MINUTES / 60,
                     "data_core_hours": n * CFD_MINUTES * CFD_CORES / 60,
                     # surrogate cost = n CFD runs; each surrogate query replaces one run
                     "break_even_queries": n})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/uncertainty.yaml"))
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("results/cost"))
    ap.add_argument("--tasks", nargs="+", default=["full", "scarce"])
    args = ap.parse_args()
    config = yaml.safe_load(args.config.read_text())
    df = add_physics_priors(add_geometric_features(load_scalars(args.data)))
    surfaces = SurfaceData.from_dir(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    bench = pd.concat([benchmark(config, df, surfaces, t) for t in args.tasks], ignore_index=True)
    bench.to_csv(args.out / "benchmark.csv", index=False)
    be = break_even(df)
    be.to_csv(args.out / "break_even.csv", index=False)
    print(be.to_string(index=False))
    print(f"Wrote results to {args.out}")


if __name__ == "__main__":
    main()
