"""Automated data, drift, and metric checks used by tests and the Prefect flow."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from model import CATEGORICAL_FEATURES, NUMERIC_FEATURES, validate_dataset


class ModelQualityError(ValueError):
    """Raised when a training run fails a required quality gate."""


def validate_data_integrity(data: pd.DataFrame) -> None:
    """Run the project data-integrity checks."""
    validate_dataset(data)


def validate_metrics(metrics: dict[str, Any]) -> None:
    """Ensure completed training produced finite, meaningful evaluation metrics."""
    regression = metrics["regression"]["test"]
    classification = metrics["classification"]["test"]
    for name, value in {**regression, **classification}.items():
        if not np.isfinite(value):
            raise ModelQualityError(f"Metric {name} is not finite.")
    if regression["mae_kg"] <= 0:
        raise ModelQualityError("Regression MAE must be positive.")
    if not 0 <= classification["f1"] <= 1:
        raise ModelQualityError("Classification F1 must be between 0 and 1.")


def detect_obvious_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    numeric_z_threshold: float = 2.5,
    categorical_tv_threshold: float = 0.35,
) -> dict[str, bool]:
    """Flag large input-distribution shifts with transparent project thresholds."""
    flags: dict[str, bool] = {}
    for column in NUMERIC_FEATURES:
        reference_std = max(float(reference[column].std(ddof=0)), 1.0)
        z_shift = abs(float(current[column].mean() - reference[column].mean()))
        flags[column] = z_shift / reference_std > numeric_z_threshold
    for column in CATEGORICAL_FEATURES:
        categories = sorted(set(reference[column]) | set(current[column]))
        reference_rate = reference[column].value_counts(normalize=True).reindex(
            categories, fill_value=0.0
        )
        current_rate = current[column].value_counts(normalize=True).reindex(
            categories, fill_value=0.0
        )
        total_variation = 0.5 * float(abs(reference_rate - current_rate).sum())
        flags[column] = total_variation > categorical_tv_threshold
    return flags


def save_evidently_drift_report(
    reference: pd.DataFrame, current: pd.DataFrame, output_path: str | Path
) -> None:
    """Save an Evidently data-drift evaluation as a JSON artifact.

    Evidently is the project's ML-testing-framework equivalent to DeepChecks.
    """
    from evidently import Report
    from evidently.presets import DataDriftPreset

    report = Report([DataDriftPreset(method="psi")], include_tests=True)
    result = report.run(reference, current)
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.json(), encoding="utf-8")


def save_quality_summary(
    metrics: dict[str, Any],
    drift_flags: dict[str, bool],
    output_path: str | Path,
) -> None:
    """Persist machine-readable pass/fail quality information."""
    validate_metrics(metrics)
    Path(output_path).write_text(
        json.dumps(
            {
                "metrics_passed": True,
                "drift_flags": drift_flags,
                "drift_detected": any(drift_flags.values()),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
