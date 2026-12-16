import asyncio

import httpx
import pytest
from pydantic import ValidationError

from main import MealInputs, ShortageRiskInputs, create_app
from predictor import MessPredictor


def test_dashboard_and_predictions_match_saved_models(trained_artifact):
    path = trained_artifact["artifact_path"]
    app = create_app(path)
    model = MessPredictor(path)

    async def check():
        transport = httpx.ASGITransport(app=app)
        async with app.router.lifespan_context(app), httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            page = await client.get("/")
            assert 'id="planner"' in page.text
            for asset in ("/frontend/style.css", "/frontend/app.js"):
                assert asset in page.text
                assert (await client.get(asset)).status_code == 200
            info = (await client.get("/metadata")).json()
            assert info["dish_meals"]["Biryani"] == "dinner"
            meal = dict(students_logged_in=1050, weekday=3, meal="dinner", dish="Biryani")
            answer = (await client.post("/predict", json=meal)).json()
            assert answer == model.predict(meal)
            batch = {**meal, "food_quantity": answer["recommended_food_quantity"]}
            risk = (await client.post("/shortage-risk", json=batch)).json()
            assert risk == model.predict_shortage(meal, batch["food_quantity"])
            assert risk["shortage_probability"] == answer["shortage_probability"]

    asyncio.run(check())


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
