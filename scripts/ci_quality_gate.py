"""CI quality gate: fail the pipeline if the freshly trained model is not deployable.

Reads the artifacts written by ``flows/training_flow.py`` and checks:
  * data integrity (schema / value ranges) on the dataset
  * metric thresholds (regression R2 + MAE, classification F1)
  * drift flags between the train and test splits (custom checks + Evidently report exists)

Exit code 0 = pass, 1 = fail (which blocks the Docker build and deploy jobs).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml_checks import validate_data_integrity  # noqa: E402
from model import load_dataset  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/mess_dataset.csv")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--min-r2", type=float, default=0.90)
    parser.add_argument("--max-mae-kg", type=float, default=15.0)
    parser.add_argument("--min-f1", type=float, default=0.60)
    parser.add_argument("--allow-drift", action="store_true")
    args = parser.parse_args()

    artifacts = Path(args.artifacts)
    failures: list[str] = []

    # 1. Data integrity
    try:
        validate_data_integrity(load_dataset(args.data))
        print("PASS data integrity")
    except Exception as error:  # noqa: BLE001 - report any validation failure
        failures.append(f"data integrity: {error}")

    # 2. Metrics
    metrics = json.loads((artifacts / "training_metrics.json").read_text())
    reg = metrics["regression"]["test"]
    clf = metrics["classification"]["test"]
    print(f"regression test: {reg}\nclassification test: {clf}")
    if reg["r2"] < args.min_r2:
        failures.append(f"regression R2 {reg['r2']:.3f} < {args.min_r2}")
    if reg["mae_kg"] > args.max_mae_kg:
        failures.append(f"regression MAE {reg['mae_kg']:.2f} kg > {args.max_mae_kg}")
    if clf["f1"] < args.min_f1:
        failures.append(f"classification F1 {clf['f1']:.3f} < {args.min_f1}")

    # 3. Drift + report artifacts
    summary = json.loads((artifacts / "quality_summary.json").read_text())
    if not summary.get("metrics_passed"):
        failures.append("quality_summary.json: metrics_passed is false")
    if summary.get("drift_detected") and not args.allow_drift:
        drifted = [name for name, flag in summary["drift_flags"].items() if flag]
        failures.append(f"drift detected in: {drifted}")
    if not (artifacts / "evidently_drift_report.json").exists():
        failures.append("Evidently drift report was not generated")

    if failures:
        print("\nQUALITY GATE FAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("\nQUALITY GATE PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
