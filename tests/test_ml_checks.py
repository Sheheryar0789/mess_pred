import pytest

from ml_checks import ModelQualityError, detect_obvious_drift, validate_metrics


def test_metric_quality_check_accepts_trained_metrics(trained_artifact):
    validate_metrics(trained_artifact["metrics"])


def test_drift_check_detects_large_student_count_shift(trained_artifact):
    reference = trained_artifact["data"].iloc[:100].copy()
    shifted = reference.copy()
    shifted["students_logged_in"] += 10_000

    flags = detect_obvious_drift(reference, shifted)

    assert flags["students_logged_in"] is True


def test_metric_quality_check_rejects_invalid_f1(trained_artifact):
    metrics = trained_artifact["metrics"].copy()
    metrics["classification"] = {
        **metrics["classification"],
        "test": {**metrics["classification"]["test"], "f1": 2.0},
    }

    with pytest.raises(ModelQualityError):
        validate_metrics(metrics)
