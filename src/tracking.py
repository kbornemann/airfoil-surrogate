"""Local MLflow experiment tracking.

Everything stays on this machine: run metadata goes into ``mlflow.db`` (SQLite) and
artifacts into ``mlruns/``, both at the repo root and both git-ignored. Override the
store with the MLFLOW_TRACKING_URI environment variable.

MLflow's anonymous usage telemetry is switched off: this module sets
MLFLOW_DISABLE_TELEMETRY=true for every script that imports it. Start the UI with it too:
    MLFLOW_DISABLE_TELEMETRY=true mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001

Log an existing baseline results folder (no retraining):
    python src/tracking.py --results results/baselines --run-name baselines-refit
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from pathlib import Path

import pandas as pd
import yaml

# Must be set before mlflow is imported anywhere in the process.
os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URI = f"sqlite:///{REPO_ROOT / 'mlflow.db'}"
DEFAULT_ARTIFACTS = (REPO_ROOT / "mlruns").as_uri()


def init(experiment: str, uri: str | None = None, artifact_location: str | None = None) -> str:
    """Point MLflow at the local store and select (or create) ``experiment``. Returns its id."""
    import mlflow

    uri = uri or os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_URI
    mlflow.set_tracking_uri(uri)
    exp = mlflow.get_experiment_by_name(experiment)
    if exp is None:
        exp_id = mlflow.create_experiment(experiment, artifact_location=artifact_location or DEFAULT_ARTIFACTS)
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


def git_commit() -> str:
    """Current commit hash, with '-dirty' if there are uncommitted changes; 'unknown' outside git."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _finite(metrics: dict) -> dict:
    """Keep numeric, finite values only (skips NaN and non-numeric columns such as val_strategy)."""
    out = {}
    for k, v in metrics.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            out[k] = float(v)
    return out


def log_baseline_summary(summary: pd.DataFrame, config: dict, run_name: str,
                         artifacts: list[Path] = ()) -> str:
    """One parent run per baseline invocation, one nested run per task/split x target x model.

    Nested runs carry the chosen hyperparameters (``hp_*``), validation and test metrics, and
    timings. The parent carries the config, the git commit and the result files. Returns the
    parent run id. Call ``init`` first.
    """
    import mlflow

    common = {"refit_on_train_plus_val": config["refit_on_train_plus_val"],
              "val_fraction": config["val_fraction"], "seed": config["seed"],
              "features": ",".join(config["features"])}
    with mlflow.start_run(run_name=run_name) as parent:
        mlflow.set_tags({"kind": "baselines", "git_commit": git_commit()})
        mlflow.log_params(common)
        mlflow.log_text(yaml.safe_dump(config, sort_keys=False), "config.yaml")
        for path in artifacts:
            mlflow.log_artifact(str(path))
        for row in summary.to_dict("records"):
            name = f"{row['task']}/{row['val_strategy']}/{row['target']}/{row['model']}"
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.set_tags({"kind": "baseline_model", "git_commit": git_commit()})
                hp = {f"hp_{k}": v for k, v in json.loads(row["params"]).items()}
                mlflow.log_params({**common, "task": row["task"], "val_strategy": row["val_strategy"],
                                   "target": row["target"], "model": row["model"], **hp})
                mlflow.log_metrics(_finite({k: v for k, v in row.items()
                                            if k.startswith(("val_", "test_")) or k in ("fit_s", "predict_us_per_query")}))
        return parent.info.run_id


def log_parent_with_children(run_name: str, config: dict, parent_params: dict, children: list[dict],
                             artifacts: list[Path] = (), kind: str = "sweep") -> str:
    """Generic: one parent run, plus one nested run per child dict with keys
    ``name``, ``params``, ``metrics`` and optional ``tags``. Call ``init`` first."""
    import mlflow

    commit = git_commit()
    with mlflow.start_run(run_name=run_name) as parent:
        mlflow.set_tags({"kind": kind, "git_commit": commit})
        mlflow.log_params(parent_params)
        mlflow.log_text(yaml.safe_dump(config, sort_keys=False), "config.yaml")
        for path in artifacts:
            mlflow.log_artifact(str(path))
        for c in children:
            with mlflow.start_run(run_name=c["name"], nested=True):
                mlflow.set_tags({"git_commit": commit, **c.get("tags", {})})
                mlflow.log_params(c["params"])
                mlflow.log_metrics(_finite(c["metrics"]))
        return parent.info.run_id


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="Output folder of train_baselines.py")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--experiment", default="baselines")
    args = ap.parse_args()
    init(args.experiment)
    summary = pd.read_csv(args.results / "summary.csv")
    config = yaml.safe_load((args.results / "config_used.yaml").read_text())
    run_id = log_baseline_summary(summary, config, args.run_name,
                                  [args.results / f for f in ("summary.csv", "selection.csv")])
    print(f"Logged {len(summary)} model runs under parent run {run_id} in experiment '{args.experiment}'")


if __name__ == "__main__":
    main()
