"""Serve the training flow as a Prefect 2 deployment (no worker or work pool).

`Flow.serve()` registers a deployment on the Prefect server and keeps this
process running: it polls the server and executes flow runs itself, so nothing
else is required. Runs start from the schedule below or from the Prefect UI
("Quick run" / "Run" on the deployment).

Environment:
    PREFECT_API_URL   Prefect server API, e.g. http://prefect-server:4200/api
    TRAINING_CRON     Cron schedule (UTC). Default: Mondays 03:00.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from flows.training_flow import training_flow  # noqa: E402

DEPLOYMENT_NAME = "mess-model-training-weekly"


def main() -> None:
    cron = os.getenv("TRAINING_CRON", "0 3 * * 1")
    training_flow.serve(
        name=DEPLOYMENT_NAME,
        cron=cron,
        tags=["mess-predictor", "training"],
        description="Retrains and versions the mess prediction models on a schedule.",
    )


if __name__ == "__main__":
    main()
