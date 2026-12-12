import json
from pathlib import Path

import joblib

from predictor import MessPredictor


def test_training_saves_metrics_and_selects_a_regression_model(trained_artifact):
    metrics = trained_artifact["metrics"]

    assert trained_artifact["artifact_path"].exists()
    assert trained_artifact["metrics_path"].exists()
    assert metrics["regression"]["selected_model"] in {
        "Random Forest Regressor",
        "ANN (MLP Regressor)",
    }
    experiments = metrics["regression"]["experiments"]
    assert len(experiments) == 3
    assert experiments[0]["model"] == "Global Mean Baseline (Dummy Regressor)"
    assert experiments[0]["role"] == "baseline"
    assert experiments[0]["test"]["mae_kg"] > 0
    assert metrics["regression"]["test"]["mae_kg"] > 0
    assert 0 <= metrics["classification"]["test"]["f1"] <= 1


def test_training_creates_a_versioned_model_registry(trained_artifact):
    artifact_path = trained_artifact["artifact_path"]
    artifact = joblib.load(artifact_path)
    registry_path = artifact_path.parent / "model_registry.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))

    assert registry["current_version"] == artifact["artifact_version"]
    entry = registry["models"][-1]
    assert entry["version"] == artifact["artifact_version"]
    assert entry["selected_regression_model"] in {
        "Random Forest Regressor",
        "ANN (MLP Regressor)",
    }
    assert (artifact_path.parent / "versions").exists()
    assert (artifact_path.parent / "versions" / Path(entry["artifact_path"]).name).exists()


def test_predictor_returns_valid_recommendation_and_shortage_risk(trained_artifact):
    predictor = MessPredictor(trained_artifact["artifact_path"])
    row = trained_artifact["data"].iloc[0]
    inputs = {
        "students_logged_in": int(row["students_logged_in"]),
        "weekday": int(row["weekday"]),
        "dish": row["dish"],
        "meal": row["meal"],
    }

    prediction = predictor.predict(inputs)
    planned = predictor.predict_shortage(inputs, 250)

    assert prediction["recommended_food_quantity"] > 0
    assert prediction["recommended_food_quantity"] % 5 == 0
    assert 0 <= prediction["shortage_probability"] <= 1
    assert isinstance(prediction["shortage_flag"], bool)
    assert planned["food_quantity"] == 250


def test_predictor_rejects_unknown_dish(trained_artifact):
    predictor = MessPredictor(trained_artifact["artifact_path"])

    try:
        predictor.recommend_food(
            {
                "students_logged_in": 1000,
                "weekday": 1,
                "dish": "Unknown Dish",
                "meal": "lunch",
            }
        )
    except ValueError as error:
        assert "Invalid dish" in str(error)
    else:
        raise AssertionError("Unknown dish should be rejected.")
