"""FastAPI service for mess food recommendations and shortage-risk checks."""

from __future__ import annotations

import os
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from generate_mess_data import DISHES
from predictor import MessPredictor


logger = logging.getLogger("mess_predictor.api")
if not logger.handlers:
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    logger.addHandler(console_handler)
logger.setLevel(logging.INFO)
logger.propagate = False


class MealInputs(BaseModel):
    """Inputs available before the kitchen prepares a meal."""

    students_logged_in: int = Field(gt=0, examples=[1050])
    weekday: int = Field(ge=1, le=7, examples=[3])
    dish: str = Field(min_length=1, examples=["Biryani"])
    meal: Literal["lunch", "dinner"] = Field(examples=["dinner"])


class ShortageRiskInputs(MealInputs):
    """Inputs for checking a specific planned quantity."""

    food_quantity: float = Field(gt=0, multiple_of=5, examples=[350])


def create_app(model_path: str | Path | None = None) -> FastAPI:
    """Create the API app; model loading happens once at server startup."""
    artifact_path = Path(
        model_path or os.getenv("MODEL_PATH", "artifacts/mess_models.joblib")
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            app.state.predictor = MessPredictor(artifact_path)
            logger.info(
                "model_loaded path=%s version=%s created_at=%s",
                artifact_path,
                app.state.predictor.artifact_version,
                app.state.predictor.created_at_utc,
            )
            yield
        except Exception:
            logger.exception("application_startup_or_runtime_failed path=%s", artifact_path)
            raise
        finally:
            logger.info("application_shutdown")

    app = FastAPI(
        title="University Mess Food Predictor",
        version="1.0.0",
        description=(
            "Predicts a recommended cooking quantity and estimates shortage risk."
        ),
        lifespan=lifespan,
    )

    frontend = Path(__file__).resolve().parent / "frontend"
    app.mount("/frontend", StaticFiles(directory=frontend), name="frontend")

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(frontend / "index.html")

    def predictor_for(request: Request) -> MessPredictor:
        return request.app.state.predictor

    @app.middleware("http")
    async def log_request(request: Request, call_next):
        """Log only operational metadata, never request bodies or predictions."""
        started_at = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "request_failed method=%s path=%s", request.method, request.url.path
            )
            raise
        logger.info(
            "request_completed method=%s path=%s status=%s duration_ms=%.1f",
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - started_at) * 1000,
        )
        return response

    @app.get("/health")
    def health(request: Request) -> dict[str, object]:
        predictor = predictor_for(request)
        return {
            "status": "ok",
            "artifact_version": predictor.artifact_version,
            "model_created_at_utc": predictor.created_at_utc,
        }

    @app.get("/metadata")
    def metadata(request: Request) -> dict[str, object]:
        info = predictor_for(request).metadata()
        info["dish_meals"] = {dish: profile[0] for dish, profile in DISHES.items()}
        return info

    @app.post("/predict")
    def predict(inputs: MealInputs, request: Request) -> dict[str, object]:
        try:
            return predictor_for(request).predict(inputs.model_dump())
        except ValueError as error:
            logger.warning("prediction_rejected reason=%s", error)
            raise HTTPException(status_code=422, detail=str(error)) from error

    @app.post("/shortage-risk")
    def shortage_risk(
        inputs: ShortageRiskInputs, request: Request
    ) -> dict[str, object]:
        try:
            core_inputs = inputs.model_dump(
                exclude={"food_quantity"},
            )
            return predictor_for(request).predict_shortage(
                core_inputs, inputs.food_quantity
            )
        except ValueError as error:
            logger.warning("shortage_risk_rejected reason=%s", error)
            raise HTTPException(status_code=422, detail=str(error)) from error

    return app


app = create_app()
