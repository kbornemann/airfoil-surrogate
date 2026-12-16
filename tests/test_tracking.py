"""Tests for src/tracking.py, against a throwaway SQLite store in a temp folder."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tracking  # noqa: E402

mlflow = pytest.importorskip("mlflow")

CONFIG = {"seed": 0, "val_fraction": 0.1, "features": ["thickness", "alpha_deg"],
          "refit_on_train_plus_val": True, "runs": [], "targets": [], "models": {}}


def _summary() -> pd.DataFrame:
    return pd.DataFrame([
        {"task": "full", "val_strategy": "random", "target": "cl", "model": "gp",
         "params": json.dumps({"kernel": "rbf"}), "val_mae": 0.01, "test_mae": 0.012,
         "test_spearman": np.nan, "fit_s": 2.0, "predict_us_per_query": 7.0},
        {"task": "aoa", "val_strategy": "edge", "target": "log_cd", "model": "poly_ridge",
         "params": json.dumps({"degree": 2, "alpha": 0.1}), "val_mae": 0.001, "test_mae": 0.002,
         "test_spearman": 0.95, "fit_s": 0.01, "predict_us_per_query": 2.0},
    ])


def test_log_baseline_summary_round_trip(tmp_path):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    exp_id = tracking.init("test-exp", uri=uri, artifact_location=(tmp_path / "mlruns").as_uri())
    art = tmp_path / "summary.csv"
    _summary().to_csv(art, index=False)
    parent = tracking.log_baseline_summary(_summary(), CONFIG, "unit-test", [art])

    runs = mlflow.search_runs(experiment_ids=[exp_id], output_format="list")
    assert len(runs) == 3  # parent + 2 nested
    children = [r for r in runs if r.data.tags.get("mlflow.parentRunId") == parent]
    assert len(children) == 2
    gp = next(r for r in children if r.data.params["model"] == "gp")
    assert gp.data.params["hp_kernel"] == "rbf"
    assert gp.data.metrics["test_mae"] == pytest.approx(0.012)
    assert "test_spearman" not in gp.data.metrics  # NaN metrics are skipped, not logged
    parent_run = mlflow.get_run(parent)
    assert parent_run.data.params["refit_on_train_plus_val"] == "True"
    assert parent_run.data.tags["git_commit"]


def test_init_reuses_existing_experiment(tmp_path):
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    loc = (tmp_path / "mlruns").as_uri()
    assert tracking.init("same", uri=uri, artifact_location=loc) == tracking.init("same", uri=uri, artifact_location=loc)


def test_importing_tracking_disables_telemetry():
    import os
    assert os.environ["MLFLOW_DISABLE_TELEMETRY"] == "true"
