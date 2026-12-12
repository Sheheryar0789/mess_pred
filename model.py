#!/usr/bin/env python3
"""Train and evaluate the mess food-quantity and shortage-risk models."""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_COLUMNS = [
    "students_logged_in",
    "weekday",
    "dish",
    "meal",
    "food_quantity",
    "shortage_flag",
]
REGRESSION_FEATURES = ["students_logged_in", "weekday", "dish", "meal"]
CLASSIFICATION_FEATURES = [*REGRESSION_FEATURES, "food_quantity"]
NUMERIC_FEATURES = ["students_logged_in", "weekday"]
CATEGORICAL_FEATURES = ["dish", "meal"]
TARGET_QUANTITY = "food_quantity"
TARGET_SHORTAGE = "shortage_flag"

RANDOM_STATE = 42
RF_TREES = 250
MLP_MAX_ITER = 500


class DataValidationError(ValueError):
    """Raised when a training CSV does not meet the project data contract."""


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Read and validate a mess dataset."""
    data = pd.read_csv(path)
    validate_dataset(data)
    return data


def validate_dataset(data: pd.DataFrame) -> None:
    """Validate the required schema and basic data-quality constraints."""
    missing = sorted(set(DATA_COLUMNS) - set(data.columns))
    extra = sorted(set(data.columns) - set(DATA_COLUMNS))
    if missing or extra:
        raise DataValidationError(
            f"Expected exactly these columns: {DATA_COLUMNS}. "
            f"Missing: {missing or 'none'}; extra: {extra or 'none'}."
        )
    if data.empty:
        raise DataValidationError("The dataset is empty.")
    if data[DATA_COLUMNS].isna().any().any():
        raise DataValidationError("The dataset contains missing values.")
    if not data["students_logged_in"].gt(0).all():
        raise DataValidationError("students_logged_in must be positive.")
    if not data["weekday"].between(1, 7).all():
        raise DataValidationError("weekday must be an integer from 1 to 7.")
    if not set(data["meal"]).issubset({"lunch", "dinner"}):
        raise DataValidationError("meal must contain only 'lunch' or 'dinner'.")
    if not set(data["shortage_flag"]).issubset({0, 1}):
        raise DataValidationError("shortage_flag must contain only 0 or 1.")
    if data["shortage_flag"].nunique() < 2:
        raise DataValidationError(
            "The dataset needs both shortage and non-shortage rows for classification."
        )
    if not data["food_quantity"].gt(0).all():
        raise DataValidationError("food_quantity must be positive.")
    if not np.allclose(data["food_quantity"] % 5, 0):
        raise DataValidationError("food_quantity must be rounded to 5 kg increments.")


def split_dataset(
    data: pd.DataFrame, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create reproducible 60% train, 20% validation, and 20% test partitions."""
    development, test = train_test_split(
        data,
        test_size=0.20,
        random_state=random_state,
        stratify=data[TARGET_SHORTAGE],
    )
    train, validation = train_test_split(
        development,
        test_size=0.25,
        random_state=random_state,
        stratify=development[TARGET_SHORTAGE],
    )
    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
    )


def make_preprocessor(numeric_features: list[str]) -> ColumnTransformer:
    """Scale numeric fields and one-hot encode categorical fields."""
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )


def regression_candidates() -> dict[str, Pipeline]:
    """Return the agreed regression experiments: RF and ANN."""
    return {
        "Random Forest Regressor": Pipeline(
            steps=[
                ("preprocess", make_preprocessor(NUMERIC_FEATURES)),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=RF_TREES,
                        min_samples_leaf=3,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "ANN (MLP Regressor)": Pipeline(
            steps=[
                ("preprocess", make_preprocessor(NUMERIC_FEATURES)),
                (
                    "model",
                    MLPRegressor(
                        hidden_layer_sizes=(32, 16),
                        early_stopping=True,
                        max_iter=MLP_MAX_ITER,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }


def classification_pipeline() -> Pipeline:
    """Return the single agreed shortage classifier."""
    return Pipeline(
        steps=[
            (
                "preprocess",
                make_preprocessor([*NUMERIC_FEATURES, "food_quantity"]),
            ),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=RF_TREES,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def regression_metrics(y_true: pd.Series, predictions: np.ndarray) -> dict[str, float]:
    """Calculate standard regression metrics."""
    return {
        "mae_kg": round(float(mean_absolute_error(y_true, predictions)), 3),
        "rmse_kg": round(float(mean_squared_error(y_true, predictions) ** 0.5), 3),
        "r2": round(float(r2_score(y_true, predictions)), 3),
    }


def classification_metrics(
    y_true: pd.Series, predictions: np.ndarray
) -> dict[str, float]:
    """Calculate shortage-classification metrics."""
    return {
        "accuracy": round(float(accuracy_score(y_true, predictions)), 3),
        "precision": round(
            float(precision_score(y_true, predictions, zero_division=0)), 3
        ),
        "recall": round(float(recall_score(y_true, predictions, zero_division=0)), 3),
        "f1": round(float(f1_score(y_true, predictions, zero_division=0)), 3),
    }


def train_models(data: pd.DataFrame) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train, select, and package the regression and classification models."""
    validate_dataset(data)
    train, validation, test = split_dataset(data)

    regression_train = train[train[TARGET_SHORTAGE] == 0]
    regression_validation = validation[validation[TARGET_SHORTAGE] == 0]
    regression_test = test[test[TARGET_SHORTAGE] == 0]
    if min(
        len(regression_train), len(regression_validation), len(regression_test)
    ) < 10:
        raise DataValidationError(
            "Not enough non-shortage rows in every split for regression evaluation."
        )

    # A deliberately simple baseline makes the improvement from the trained
    # regressors explicit in the experiment log. It is never eligible for
    # deployment.
    baseline = DummyRegressor(strategy="mean")
    baseline.fit(
        regression_train[REGRESSION_FEATURES], regression_train[TARGET_QUANTITY]
    )
    baseline_validation = regression_metrics(
        regression_validation[TARGET_QUANTITY],
        baseline.predict(regression_validation[REGRESSION_FEATURES]),
    )
    baseline_test = regression_metrics(
        regression_test[TARGET_QUANTITY],
        baseline.predict(regression_test[REGRESSION_FEATURES]),
    )
    experiments: list[dict[str, Any]] = [
        {
            "model": "Global Mean Baseline (Dummy Regressor)",
            "role": "baseline",
            "validation": baseline_validation,
            "test": baseline_test,
        }
    ]
    selected_name: str | None = None
    selected_model: Pipeline | None = None
    best_validation_mae = float("inf")

    for name, candidate in regression_candidates().items():
        candidate.fit(
            regression_train[REGRESSION_FEATURES],
            regression_train[TARGET_QUANTITY],
        )
        validation_prediction = candidate.predict(
            regression_validation[REGRESSION_FEATURES]
        )
        validation_result = regression_metrics(
            regression_validation[TARGET_QUANTITY], validation_prediction
        )
        experiments.append(
            {"model": name, "role": "candidate", "validation": validation_result}
        )
        if validation_result["mae_kg"] < best_validation_mae:
            best_validation_mae = validation_result["mae_kg"]
            selected_name = name
            selected_model = candidate

    assert selected_name is not None and selected_model is not None
    selected_test_prediction = selected_model.predict(
        regression_test[REGRESSION_FEATURES]
    )
    selected_test_metrics = regression_metrics(
        regression_test[TARGET_QUANTITY], selected_test_prediction
    )

    # Refit the selected estimator on all non-shortage development rows only
    # after model selection, then save it for API inference.
    selected_regression = clone(regression_candidates()[selected_name])
    regression_development = pd.concat(
        [regression_train, regression_validation], ignore_index=True
    )
    selected_regression.fit(
        regression_development[REGRESSION_FEATURES],
        regression_development[TARGET_QUANTITY],
    )

    classifier_for_validation = classification_pipeline()
    classifier_for_validation.fit(
        train[CLASSIFICATION_FEATURES], train[TARGET_SHORTAGE]
    )
    validation_classification_prediction = classifier_for_validation.predict(
        validation[CLASSIFICATION_FEATURES]
    )
    validation_classification_metrics = classification_metrics(
        validation[TARGET_SHORTAGE], validation_classification_prediction
    )

    # Refit on train + validation before the one-time final test evaluation.
    classifier = classification_pipeline()
    classification_development = pd.concat([train, validation], ignore_index=True)
    classifier.fit(
        classification_development[CLASSIFICATION_FEATURES],
        classification_development[TARGET_SHORTAGE],
    )
    test_classification_prediction = classifier.predict(test[CLASSIFICATION_FEATURES])
    test_classification_metrics = classification_metrics(
        test[TARGET_SHORTAGE], test_classification_prediction
    )

    metrics: dict[str, Any] = {
        "dataset_rows": int(len(data)),
        "split_rows": {
            "train": int(len(train)),
            "validation": int(len(validation)),
            "test": int(len(test)),
        },
        "shortage_rate": round(float(data[TARGET_SHORTAGE].mean()), 3),
        "regression": {
            "trained_on": "non-shortage rows only",
            "experiments": experiments,
            "selected_model": selected_name,
            "test": selected_test_metrics,
        },
        "classification": {
            "selected_model": "Random Forest Classifier",
            "validation": validation_classification_metrics,
            "test": test_classification_metrics,
        },
    }
    created_at = datetime.now(timezone.utc)
    artifact = {
        "artifact_version": created_at.strftime("%Y%m%dT%H%M%S%fZ"),
        "created_at_utc": created_at.isoformat(),
        "regression_model": selected_regression,
        "classification_model": classifier,
        "regression_features": REGRESSION_FEATURES,
        "classification_features": CLASSIFICATION_FEATURES,
        "options": {
            "dish": sorted(data["dish"].unique().tolist()),
            "meal": sorted(data["meal"].unique().tolist()),
        },
        "metrics": metrics,
    }
    return artifact, metrics


def save_artifacts(
    artifact: dict[str, Any],
    metrics: dict[str, Any],
    model_out: str | Path,
    metrics_out: str | Path,
) -> dict[str, str]:
    """Save an immutable version, current artifact, metrics, and registry entry."""
    model_path = Path(model_out)
    metrics_path = Path(metrics_out)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    model_version = str(artifact["artifact_version"])
    versions_dir = model_path.parent / "versions"
    versions_dir.mkdir(parents=True, exist_ok=True)
    versioned_model_path = versions_dir / (
        f"{model_path.stem}_{model_version}{model_path.suffix}"
    )

    # Keep a historical model for rollback and refresh the stable path used by
    # the API. copy2 works on Linux and Windows without relying on symlinks.
    joblib.dump(artifact, versioned_model_path)
    shutil.copy2(versioned_model_path, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    registry_path = model_path.parent / "model_registry.json"
    if registry_path.exists():
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    else:
        registry = {"current_version": None, "models": []}
    registry["models"] = [
        item for item in registry["models"] if item["version"] != model_version
    ]
    registry["models"].append(
        {
            "version": model_version,
            "created_at_utc": artifact["created_at_utc"],
            "artifact_path": str(versioned_model_path),
            "selected_regression_model": metrics["regression"]["selected_model"],
            "regression_test": metrics["regression"]["test"],
            "classification_test": metrics["classification"]["test"],
        }
    )
    registry["current_version"] = model_version
    registry_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return {
        "versioned_model_path": str(versioned_model_path),
        "registry_path": str(registry_path),
    }


def train_and_save(
    data_path: str | Path,
    model_out: str | Path = "artifacts/mess_models.joblib",
    metrics_out: str | Path = "artifacts/training_metrics.json",
) -> dict[str, Any]:
    """Load data, train both models, and write reusable artifacts."""
    data = load_dataset(data_path)
    artifact, metrics = train_models(data)
    save_artifacts(artifact, metrics, model_out, metrics_out)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/mess_dataset.csv")
    parser.add_argument("--model-out", default="artifacts/mess_models.joblib")
    parser.add_argument("--metrics-out", default="artifacts/training_metrics.json")
    args = parser.parse_args()

    metrics = train_and_save(args.data, args.model_out, args.metrics_out)
    print(json.dumps(metrics, indent=2))
    print(f"Saved model artifact to {args.model_out}")


if __name__ == "__main__":
    main()
