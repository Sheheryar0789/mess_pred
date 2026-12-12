from __future__ import annotations

import sys
from pathlib import Path

import pytest

# The `pytest` console script can put tests/ before the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import model
from generate_mess_data import generate_data


@pytest.fixture(scope="session")
def trained_artifact(tmp_path_factory):
    """Create a small real artifact once for predictor and API tests."""
    workdir = tmp_path_factory.mktemp("trained_model")
    data_path = workdir / "mess_dataset.csv"
    artifact_path = workdir / "mess_models.joblib"
    metrics_path = workdir / "training_metrics.json"

    data = generate_data(days=220, seed=101)
    data.to_csv(data_path, index=False)

    # Keep tests fast while still exercising both RF and ANN training paths.
    original_trees, original_iterations = model.RF_TREES, model.MLP_MAX_ITER
    model.RF_TREES, model.MLP_MAX_ITER = 20, 120
    try:
        metrics = model.train_and_save(data_path, artifact_path, metrics_path)
    finally:
        model.RF_TREES, model.MLP_MAX_ITER = original_trees, original_iterations

    return {
        "data": data,
        "artifact_path": artifact_path,
        "metrics": metrics,
        "metrics_path": metrics_path,
    }
