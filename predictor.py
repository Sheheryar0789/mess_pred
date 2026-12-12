"""Inference layer for the trained mess food-quantity and shortage models."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import joblib
import numpy as np
import pandas as pd

from model import CLASSIFICATION_FEATURES, REGRESSION_FEATURES


class MessPredictor:
    """Load one trained artifact and expose validated Python predictions."""

    def __init__(self, model_path: str | Path = "artifacts/mess_models.joblib"):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at {self.model_path}. "
                "Run the Prefect training flow or model.py first."
            )
        artifact = joblib.load(self.model_path)
        self.regression_model = artifact["regression_model"]
        self.classification_model = artifact["classification_model"]
        self.regression_features = artifact.get(
            "regression_features", REGRESSION_FEATURES
        )
        self.classification_features = artifact.get(
            "classification_features", CLASSIFICATION_FEATURES
        )
        self.options_data = artifact["options"]
        self.metrics = artifact.get("metrics", {})
        self.artifact_version = artifact.get("artifact_version", 1)
        self.created_at_utc = artifact.get("created_at_utc")

    def options(self) -> dict[str, Any]:
        """Return valid categorical choices and core input constraints."""
        return {
            **self.options_data,
            "weekday": {"minimum": 1, "maximum": 7},
            "students_logged_in": {"minimum": 1},
            "food_quantity": {"minimum": 1, "multiple_of": 5},
        }

    def metadata(self) -> dict[str, Any]:
        """Return artifact metadata for API clients and debugging."""
        return {
            "artifact_version": self.artifact_version,
            "created_at_utc": self.created_at_utc,
            "options": self.options(),
            "metrics": self.metrics,
        }

    def recommend_food(self, inputs: Mapping[str, Any]) -> float:
        """Predict and round the recommended cooking amount up to 5 kg."""
        row = self._validate_core_inputs(inputs)
        prediction = float(
            self.regression_model.predict(
                pd.DataFrame([row], columns=self.regression_features)
            )[0]
        )
        return float(np.ceil(max(prediction, 5) / 5) * 5)

    def predict_shortage(
        self, inputs: Mapping[str, Any], food_quantity: float
    ) -> dict[str, Any]:
        """Predict shortage risk for a kitchen-provided planned amount."""
        row = self._validate_core_inputs(inputs)
        quantity = self._validate_food_quantity(food_quantity)
        classifier_row = {**row, "food_quantity": quantity}
        frame = pd.DataFrame([classifier_row], columns=self.classification_features)
        probability = float(self.classification_model.predict_proba(frame)[0, 1])
        return {
            "food_quantity": quantity,
            "shortage_probability": round(probability, 4),
            "shortage_flag": bool(probability >= 0.5),
        }

    def predict(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        """Recommend food first, then assess shortage risk for that amount."""
        food_quantity = self.recommend_food(inputs)
        shortage = self.predict_shortage(inputs, food_quantity)
        return {
            "recommended_food_quantity": food_quantity,
            **shortage,
        }

    def _validate_core_inputs(self, inputs: Mapping[str, Any]) -> dict[str, Any]:
        required = set(self.regression_features)
        missing = sorted(required - set(inputs))
        if missing:
            raise ValueError(f"Missing input fields: {missing}")

        try:
            students_logged_in = int(inputs["students_logged_in"])
            weekday = int(inputs["weekday"])
        except (TypeError, ValueError) as error:
            raise ValueError("students_logged_in and weekday must be integers.") from error

        if students_logged_in <= 0:
            raise ValueError("students_logged_in must be positive.")
        if not 1 <= weekday <= 7:
            raise ValueError("weekday must be between 1 and 7.")

        dish = str(inputs["dish"]).strip()
        meal = str(inputs["meal"]).strip().lower()
        if dish not in self.options_data["dish"]:
            raise ValueError(
                f"Invalid dish: {dish!r}. Allowed values: {self.options_data['dish']}"
            )
        if meal not in self.options_data["meal"]:
            raise ValueError(
                f"Invalid meal: {meal!r}. Allowed values: {self.options_data['meal']}"
            )
        return {
            "students_logged_in": students_logged_in,
            "weekday": weekday,
            "dish": dish,
            "meal": meal,
        }

    @staticmethod
    def _validate_food_quantity(food_quantity: float) -> float:
        try:
            quantity = float(food_quantity)
        except (TypeError, ValueError) as error:
            raise ValueError("food_quantity must be a number.") from error
        if quantity <= 0:
            raise ValueError("food_quantity must be positive.")
        if quantity % 5 != 0:
            raise ValueError("food_quantity must be in 5 kg increments.")
        return quantity
