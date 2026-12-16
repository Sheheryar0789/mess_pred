# Project State — University Mess Food Waste Predictor

## Current status

The FastAPI service includes a responsive meal planner at `/`. The Docker image packages the dashboard with the models. Compose adds scheduling, Prefect and PostgreSQL. GitHub Actions tests the image before publication and supports deployment to a configured Hugging Face Space.

## Current architecture

```text
generate_mess_data.py
        -> datasets/mess_dataset.csv
        -> flows/training_flow.py
        -> artifacts/mess_models.joblib
        -> main.py (FastAPI) -> frontend/ (MessPlan)
```

The dataset contains exactly six columns:

- `students_logged_in`
- `weekday` (`1` through `7`)
- `dish`
- `meal` (`lunch` or `dinner`)
- `food_quantity` (planned food, rounded to 5 kg)
- `shortage_flag` (`0` or `1`)

## Implemented ML design

| Component | Inputs | Target | Training data / model |
| --- | --- | --- | --- |
| Quantity regression | `students_logged_in`, `weekday`, `dish`, `meal` | `food_quantity` | Non-shortage rows only; logs a global-mean baseline and compares Random Forest Regressor with ANN/MLP on validation MAE. |
| Shortage classification | Regression inputs plus `food_quantity` | `shortage_flag` | All rows; Random Forest Classifier with balanced class weights. |

Both pipelines standardize numeric inputs and one-hot encode `dish` and `meal`. The saved regression model is whichever candidate has lower validation MAE; the baseline is comparison-only.

## Latest local training result

Dataset: `2,520` generated rows using seed `42`.

- Shortage rate: `22.6%`.
- Baseline regression test MAE / RMSE / R²: `68.345 kg` / `76.016 kg` / `-0.001`.
- Selected regression model: Random Forest Regressor.
- Regression validation MAE: `8.587 kg` (ANN: `8.670 kg`).
- Regression test MAE / RMSE / R²: `8.128 kg` / `10.568 kg` / `0.981`.
- Classification test accuracy / precision / recall / F1: `0.857` / `0.654` / `0.781` / `0.712`.

These values can change when the synthetic dataset seed, size, or generator rules change.

## Implemented application components

- `generate_mess_data.py` — creates the six-column synthetic dataset.
- `model.py` — validates data, trains/evaluates models, and writes the Joblib artifact.
- `predictor.py` — validated inference layer over the saved artifact.
- `flows/training_flow.py` — Prefect tasks for ingestion, validation, feature preparation, training, ML checks, and persistence.
- `ml_checks.py` — data integrity, metric validation, basic drift flags, and Evidently PSI report generation.
- `main.py` — FastAPI application.
- `tests/` — generator/data, model/predictor, ML-check, and API-contract tests.

Every training run writes an immutable artifact under `artifacts/versions/` and records it in `artifacts/model_registry.json`. `artifacts/mess_models.joblib` remains the current API artifact.

## API status

The API routes are implemented:

- `GET /` for the planner and `/frontend/` for its static files
- `GET /health`
- `GET /metadata`
- `POST /predict`
- `POST /shortage-risk`

Full route descriptions, JSON examples, and runnable `curl` requests are in [documentation.md](documentation.md#fastapi-service).

The application logs model startup/version information, request operational metadata, validation rejections, and unexpected failures without recording request bodies.

## Prefect reliability

The Prefect flow has retries for ingestion, validation, training, quality checks, and artifact persistence. It catches flow failures, sends a success/failure notification when `DISCORD_WEBHOOK_URL` in `flows/training_flow.py` is configured, logs a skipped notification when it is empty, and re-raises failures so they are visible to the caller.

## How to run

From an activated virtual environment:

```bash
python generate_mess_data.py --out datasets
python flows/training_flow.py
uvicorn main:app --reload
pytest
```

Fresh-clone instructions for Linux and Windows PowerShell are in [documentation.md](documentation.md#start-from-a-fresh-github-clone).

## Verification

Run `pytest` to check the application and models. Container smoke checks cover the dashboard assets, metadata, health and both prediction operations.

The model artifact is ignored by Git. Docker trains it during the build. Start with `docker compose up --build -d api` and open [the planner](http://localhost:8000/).
