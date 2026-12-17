"""Uncertainty estimates: MLP deep ensembles vs GP predictive standard deviation.

Usage:
    python src/uncertainty.py --config configs/uncertainty.yaml --data data/processed --out results/uncertainty

For each run and target, every model gives a prediction mu and an uncertainty sigma in its own
target space (Cl for lift, log Cd for drag). The checks:
  coverage_XX   fraction of test cases inside the central XX% interval mu +- z*sigma
                (calibrated: coverage_90 ~ 0.90; lower = overconfident, higher = underconfident)
  z_std         std of (error / sigma); 1 if the sigmas have the right size on average
  nll           mean Gaussian negative log-likelihood (lower is better; rewards being right AND sharp)
  spearman_err_sigma   rank correlation between |error| and sigma: does "unsure" point at "wrong"?
  sigma_median  typical predicted uncertainty (sharpness)
Accuracy of the mean prediction (in Cl / Cd units) is reported alongside.

Recalibration (agreed 2026-12-17): every model is also fitted on train only and predicts val;
one factor per model and run multiplies its sigma (the factor maximising the Gaussian likelihood
on val). Rows with calibrated=True use the scaled sigma; calibrated=False is the raw sigma.

Writes summary.csv, predictions.csv and calibration.csv; logs to MLflow (experiment 'uncertainty').
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed
from scipy import stats

import tracking  # noqa: F401  (also disables MLflow telemetry)
from data import add_geometric_features, load_scalars, make_split
from evaluate import SELECTION_METRIC, regression_metrics
from models import make_model
from physics import TRANSFORMS, add_physics_priors, prior_values

CURVE_LEVELS = np.round(np.arange(0.05, 1.0, 0.05), 2)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def interval_coverage(z_true, mu, sigma, level: float) -> float:
    half = stats.norm.ppf(0.5 + level / 2) * sigma
    return float(np.mean(np.abs(z_true - mu) <= half))


def uncertainty_metrics(z_true, mu, sigma, levels) -> dict:
    sigma = np.maximum(np.asarray(sigma, float), 1e-12)
    err = z_true - mu
    out = {f"coverage_{int(round(100 * lv))}": interval_coverage(z_true, mu, sigma, lv) for lv in levels}
    out["z_std"] = float(np.std(err / sigma))
    out["nll"] = float(np.mean(0.5 * np.log(2 * np.pi * sigma ** 2) + 0.5 * (err / sigma) ** 2))
    out["spearman_err_sigma"] = float(stats.spearmanr(np.abs(err), sigma).statistic)
    out["sigma_median"] = float(np.median(sigma))
    return out


def calibration_curve(z_true, mu, sigma) -> pd.DataFrame:
    sigma = np.maximum(sigma, 1e-12)
    return pd.DataFrame({"expected": CURVE_LEVELS,
                         "observed": [interval_coverage(z_true, mu, sigma, lv) for lv in CURVE_LEVELS]})


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def _train_member(params, training, X, z, X_te, seed):
    import torch

    torch.set_num_threads(1)
    from mlp import MLPRegressor

    p = dict(params)
    epochs = p.pop("epochs")
    m = MLPRegressor(**p, **training, seed=seed)
    t0 = time.perf_counter()
    m.fit(X, z, epochs=epochs)
    return m.predict(X_te), time.perf_counter() - t0


def mlp_ensemble(params, training, X, z, X_te, seeds, n_jobs=1):
    """Mean and std over members (std with ddof=1), plus each member's predictions."""
    out = Parallel(n_jobs=n_jobs)(delayed(_train_member)(params, training, X, z, X_te, s) for s in seeds)
    members = np.stack([o[0] for o in out])
    return members.mean(0), members.std(0, ddof=1), members, float(np.sum([o[1] for o in out]))


def gp_predict(family, params, X, z, X_te, seed=0):
    model = make_model(family, params, n_features=X.shape[1], seed=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.perf_counter()
        model.fit(X, z)
        fit_s = time.perf_counter() - t0
        mu, sigma = model.predict(X_te, return_std=True)
    return mu, sigma, fit_s


def _selected(path: Path, model: str | None = None) -> dict:
    s = pd.read_csv(path)
    if model:
        s = s[s.model == model]
    return {(r.task, r.val_strategy, r.target): json.loads(r.params) for r in s.itertuples()}


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def nll_scale(z_true, mu, sigma) -> float:
    """Single factor s for sigma that maximises the Gaussian likelihood: s^2 = mean((err/sigma)^2)."""
    sigma = np.maximum(np.asarray(sigma, float), 1e-12)
    return float(np.sqrt(np.mean(((z_true - mu) / sigma) ** 2)))


def run(config: dict, df: pd.DataFrame, n_jobs: int = 1):
    """Raw and recalibrated uncertainty for every run, target and model.

    Recalibration: each model is also fitted on train only and predicts val; the factor that
    best fits val (``nll_scale``) multiplies the test sigma of the model refit on train + val.
    """
    features, levels = config["features"], config["levels"]
    mlp_sel = _selected(Path(config["mlp"]["selected_from"]), "mlp")
    gp_sel = {m: _selected(Path(config["gp"]["selected_from"]), m) for m in config["gp"]["models"]}
    summary, preds, curves = [], [], []

    frames = {}
    for r in config["runs"]:
        split = make_split(df, r["task"], r["val_strategy"], config["val_fraction"], config["seed"])
        tr, va, te = split.frames(df)
        frames[(r["task"], r["val_strategy"])] = (tr, va, pd.concat([tr, va], ignore_index=True), te)
    tasks = [(r["task"], r["val_strategy"], t) for r in config["runs"] for t in config["targets"]]

    def xz(frame, t):
        fwd = TRANSFORMS[t["transform"]][0]
        return frame[features].to_numpy(float), fwd(frame[t["column"]].to_numpy(float), prior_values(frame, t))

    # Every MLP member of every run/target, in one parallel pool:
    # "test" = refit on train + val, predict test; "val" = train only, predict val (for the scale).
    jobs = []
    for task, val, t in tasks:
        tr, va, fit, te = frames[(task, val)]
        params = mlp_sel[(task, val, t["name"])]
        for s in config["mlp"]["seeds"]:
            jobs.append(((task, val, t["name"], "test"), s, params, *xz(fit, t), xz(te, t)[0]))
            jobs.append(((task, val, t["name"], "val"), s, params, *xz(tr, t), xz(va, t)[0]))
    print(f"Training {len(jobs)} MLP members on {n_jobs} workers...", flush=True)
    t0 = time.perf_counter()
    out = Parallel(n_jobs=n_jobs)(delayed(_train_member)(p, config["mlp"]["training"], X, z, Xt, s)
                                  for _, s, p, X, z, Xt in jobs)
    print(f"  done in {time.perf_counter() - t0:.0f}s", flush=True)
    members: dict[tuple, list] = {}
    for job, (pred, fit_s) in zip(jobs, out):
        members.setdefault(job[0], []).append((pred, fit_s))

    for task, val, t in tasks:
        tr, va, fit, te = frames[(task, val)]
        inv = TRANSFORMS[t["transform"]][1]
        p_te = prior_values(te, t)
        y_te = te[t["column"]].to_numpy(float)
        X_fit, z_fit = xz(fit, t)
        X_tr, z_tr = xz(tr, t)
        X_va, z_va = xz(va, t)
        X_te, z_te = xz(te, t)
        key = {"task": task, "val_strategy": val, "target": t["name"]}
        metric = SELECTION_METRIC[t["column"]]

        # (test mu, test sigma, val mu, val sigma, fit seconds, params)
        mt = np.stack([p for p, _ in members[(task, val, t["name"], "test")]])
        mv = np.stack([p for p, _ in members[(task, val, t["name"], "val")]])
        candidates = {"mlp_ensemble": (mt.mean(0), mt.std(0, ddof=1), mv.mean(0), mv.std(0, ddof=1),
                                       sum(f for _, f in members[(task, val, t["name"], "test")]),
                                       json.dumps(mlp_sel[(task, val, t["name"])]))}
        member_err = np.mean([regression_metrics(y_te, inv(mi, p_te))[metric] for mi in mt])
        for fam in config["gp"]["models"]:
            params = gp_sel[fam][(task, val, t["name"])]
            mu, sigma, fit_s = gp_predict(fam, params, X_fit, z_fit, X_te, config["seed"])
            mu_v, sigma_v, _ = gp_predict(fam, params, X_tr, z_tr, X_va, config["seed"])
            candidates[fam] = (mu, sigma, mu_v, sigma_v, fit_s, json.dumps(params))

        for model, (mu, sigma, mu_v, sigma_v, fit_s, params) in candidates.items():
            acc = regression_metrics(y_te, inv(mu, p_te))
            scale = nll_scale(z_va, mu_v, sigma_v)
            for calibrated, sig in ((False, sigma), (True, scale * sigma)):
                unc = uncertainty_metrics(z_te, mu, sig, levels)
                row = {**key, "model": model, "calibrated": calibrated, "scale": scale if calibrated else 1.0,
                       "params": params, **{f"test_{k}": v for k, v in acc.items()}, **unc, "fit_s": fit_s}
                if model == "mlp_ensemble":
                    row["single_member_" + metric] = member_err
                summary.append(row)
                preds.append(pd.DataFrame({**key, "model": model, "calibrated": calibrated,
                                           "name": te["name"].to_numpy(), "y_true": y_te, "y_pred": inv(mu, p_te),
                                           "z_true": z_te, "z_mu": mu, "z_sigma": sig}))
                curves.append(calibration_curve(z_te, mu, sig).assign(**key, model=model, calibrated=calibrated))
            raw = summary[-2]; cal = summary[-1]
            print(f"  {task}/{val} {t['name']:13s} {model:12s} {metric}={acc[metric]:.4g}  scale={scale:5.2f}  "
                  f"cov90 {raw['coverage_90']:.2f} -> {cal['coverage_90']:.2f}  "
                  f"nll {raw['nll']:.2f} -> {cal['nll']:.2f}", flush=True)
    return pd.DataFrame(summary), pd.concat(preds, ignore_index=True), pd.concat(curves, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("configs/uncertainty.yaml"))
    ap.add_argument("--data", type=Path, default=Path("data/processed"))
    ap.add_argument("--out", type=Path, default=Path("results/uncertainty"))
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--experiment", default="uncertainty")
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args()

    config = yaml.safe_load(args.config.read_text())
    df = add_physics_priors(add_geometric_features(load_scalars(args.data)))
    args.out.mkdir(parents=True, exist_ok=True)
    summary, preds, curves = run(config, df, args.jobs)
    summary.to_csv(args.out / "summary.csv", index=False)
    preds.to_csv(args.out / "predictions.csv", index=False)
    curves.to_csv(args.out / "calibration.csv", index=False)
    (args.out / "config_used.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"Wrote results to {args.out}")

    if not args.no_mlflow:
        tracking.init(args.experiment)
        children = [{"name": f"{r.task}/{r.val_strategy}/{r.target}/{r.model}" + ("/calibrated" if r.calibrated else ""),
                     "params": {"task": r.task, "val_strategy": r.val_strategy, "target": r.target, "model": r.model,
                                "calibrated": r.calibrated},
                     "metrics": {k: v for k, v in r._asdict().items()
                                 if k not in ("task", "val_strategy", "target", "model", "params", "calibrated")},
                     "tags": {"kind": "uncertainty"}} for r in summary.itertuples(index=False)]
        parent = {"n_members": len(config["mlp"]["seeds"]), "gp_models": ",".join(config["gp"]["models"])}
        run_id = tracking.log_parent_with_children(args.out.name, config, parent, children,
                                                   [args.out / "summary.csv", args.out / "calibration.csv"],
                                                   kind="uncertainty")
        print(f"Logged {len(children)} runs to MLflow experiment '{args.experiment}', parent run {run_id}")


if __name__ == "__main__":
    main()
