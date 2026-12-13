"""Prefect orchestration for the mess-model training workflow."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pandas as pd
from prefect import flow, get_run_logger, task
from prefect.task_runners import SequentialTaskRunner

# Allow both `python flows/training_flow.py` and
# `python -m flows.training_flow` from the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Paste your Discord webhook URL between the quotes to enable notifications.
# Leave empty to disable them.
DISCORD_WEBHOOK_URL = "https://discord.com/api/webhooks/1581504895574351892/A5HoxU9ltIpwXb77ehQQnrqQmctZErAhKvNPDt8HikZAhZX669lUJFVTQlwjc6X8PkXh"

from ml_checks import (
    detect_obvious_drift,
    save_evidently_drift_report,
    save_quality_summary,
    validate_data_integrity,
)
from model import (
    load_dataset,
    save_artifacts,
    split_dataset,
    train_models,
)


@task(retries=2, retry_delay_seconds=2)
def ingest_data(data_path: str) -> pd.DataFrame:
    """Read the generated CSV."""
    return load_dataset(data_path)


@task(retries=1, retry_delay_seconds=2)
def validate_data(data: pd.DataFrame) -> pd.DataFrame:
    """Check the required schema and values before model work begins."""
    validate_data_integrity(data)
    return data


@task
def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Keep the six approved fields; encoding remains inside sklearn pipelines."""
    return data.copy()


@task(retries=1, retry_delay_seconds=2)
def train_and_evaluate(data: pd.DataFrame) -> tuple[dict, dict]:
    """Train regression and classification models and collect their metrics."""
    return train_models(data)


@task(retries=1, retry_delay_seconds=2)
def run_ml_quality_checks(
    data: pd.DataFrame, metrics: dict, output_dir: str
) -> dict[str, bool]:
    """Run drift detection and save Evidently plus project quality artifacts."""
    train, _, test = split_dataset(data)
    output_path = Path(output_dir)
    drift_flags = detect_obvious_drift(train, test)
    save_evidently_drift_report(
        train,
        test,
        output_path / "evidently_drift_report.json",
    )
    save_quality_summary(metrics, drift_flags, output_path / "quality_summary.json")
    return drift_flags


@task(retries=1, retry_delay_seconds=2)
def persist_artifacts(
    artifact: dict,
    metrics: dict,
    model_out: str,
    output_dir: str,
) -> None:
    """Save the selected models and their experiment metrics."""
    save_artifacts(
        artifact,
        metrics,
        model_out,
        Path(output_dir) / "training_metrics.json",
    )


def send_notification(status: str, message: str) -> bool:
    """Log a result and optionally post it to a configured Discord/Slack webhook."""
    logger = get_run_logger()
    logger.info("%s: %s", status, message)
    webhook_url = DISCORD_WEBHOOK_URL.strip()
    if not webhook_url:
        logger.info("Notification skipped: DISCORD_WEBHOOK_URL is not configured.")
        return False
    payload = json.dumps({"content": f"Mess model training {status}: {message}"}).encode()
    request = Request(
        webhook_url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            # Avoid Cloudflare's browser-integrity block for Python's default
            # `Python-urllib/x.y` signature.
            "User-Agent": "MessPred/1.0 (semester-project webhook notifier)",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=10):
            pass
        logger.info("Notification delivered to configured webhook.")
        return True
    except HTTPError as error:
        # Discord returns a short JSON error body (for example, invalid token
        # or missing access). It is safe to log that response but never the URL.
        response_body = error.read().decode("utf-8", errors="replace")[:500]
        logger.warning(
            "Notification webhook rejected: HTTP %s: %s", error.code, response_body
        )
        return False
    except (OSError, ValueError) as error:
        logger.warning("Notification webhook failed: %s", error)
        return False


@flow(name="mess-model-training", task_runner=SequentialTaskRunner())
def training_flow(
    data_path: str = "datasets/mess_dataset.csv",
    model_out: str = "artifacts/mess_models.joblib",
    output_dir: str = "artifacts",
) -> dict:
    """Execute the full reusable training, validation, and artifact workflow."""
    try:
        data = ingest_data(data_path)
        validated_data = validate_data(data)
        features = prepare_features(validated_data)
        artifact, metrics = train_and_evaluate(features)
        drift_flags = run_ml_quality_checks(features, metrics, output_dir)
        persist_artifacts(artifact, metrics, model_out, output_dir)
        send_notification(
            "succeeded",
            f"Saved model to {model_out}; drift flags: {drift_flags}",
        )
        return metrics
    except Exception as error:
        send_notification("failed", str(error))
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/mess_dataset.csv")
    parser.add_argument("--model-out", default="artifacts/mess_models.joblib")
    parser.add_argument("--output-dir", default="artifacts")
    args = parser.parse_args()
    training_flow(args.data, args.model_out, args.output_dir)



# export PREFECT_NOTIFICATION_WEBHOOK='https://discord.com/api/webhooks/1581383051840061520/CW0LkUzm9r3f5MVgYfOQXLjVZ5E5fiTioWHT9Wj_jDasDCpGDNmIm2jOIrWWPlSHAq0Q'
# python flows/training_flow.py
