import pytest
from pydantic import ValidationError

from main import MealInputs, ShortageRiskInputs, create_app


def test_api_exposes_only_the_required_routes():
    app = create_app("artifacts/example.joblib")
    paths = {route.path for route in app.routes}

    assert {"/health", "/metadata", "/predict", "/shortage-risk"}.issubset(paths)
    assert "/predict-batch" not in paths


def test_api_request_models_accept_valid_input():
    meal = MealInputs(
        students_logged_in=1000,
        weekday=3,
        dish="Biryani",
        meal="dinner",
    )
    risk = ShortageRiskInputs(
        students_logged_in=1000,
        weekday=3,
        dish="Biryani",
        meal="dinner",
        food_quantity=350,
    )

    assert meal.weekday == 3
    assert risk.food_quantity == 350


def test_api_request_models_reject_invalid_values():
    with pytest.raises(ValidationError):
        MealInputs(
            students_logged_in=0,
            weekday=8,
            dish="Biryani",
            meal="breakfast",
        )
    with pytest.raises(ValidationError):
        ShortageRiskInputs(
            students_logged_in=1000,
            weekday=1,
            dish="Daal",
            meal="lunch",
            food_quantity=333,
        )
