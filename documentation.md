# University Mess Food Waste Predictor

This project predicts how much food a university mess should prepare and estimates whether a planned quantity could fall short. It uses synthetic data so the complete ML, API, orchestration, and testing workflow can be demonstrated without exposing student or mess records.

## System flow

```text
generate_mess_data.py
        |
        v
datasets/mess_dataset.csv
        |
        v
flows/training_flow.py (Prefect)
        |-- data and metric checks
        |-- regression experiment selection
        |-- shortage classifier training
        `-- artifacts/mess_models.joblib
                    |
                    v
             FastAPI (main.py)
                    |
                    v
             MessPlan (frontend/)
```

The Docker build trains on the included dataset. For a Python launch, train locally before starting the API.

## Dashboard

Open [the planner](http://localhost:8000/) after starting FastAPI or running `docker compose up --build -d api`. The browser retrieves the model version, test metrics and dish options from `/metadata`. The dish menu uses the meal assignments in `generate_mess_data.py`. Monday is 1 and Sunday is 7.

1. Select **Recommend quantity**, set the weekday, meal, dish and signup count, then select **Predict quantity**. The server rounds the recommendation up to a 5 kg batch before scoring it.
2. Switch to **Check a batch**. Keep the same inputs and enter the recommended amount. The shortage risk should match. Try a smaller amount to compare the model response.
3. The gauge displays the probability returned by the server. The warning follows the classifier flag at a threshold of 0.5. A low score cannot guarantee enough food.
4. **Reset** restores the example. **Clear history** removes the last ten manual submissions stored in this tab. The initial example and resets do not add history entries.

Use **Model details** for the artifact version and test scores. The dashboard and API share a port. Rebuild the image after editing the frontend. If the service is unavailable, check `docker compose logs api` and [health](http://localhost:8000/health).

## Dataset

`generate_mess_data.py` creates one lunch and one dinner record per simulated day. The CSV has exactly these columns:

| Column | Meaning |
| --- | --- |
| `students_logged_in` | Number of students registered for that meal. |
| `weekday` | Day number from `1` (Monday) through `7` (Sunday). |
| `dish` | The meal's dish name. |
| `meal` | Either `lunch` or `dinner`. |
| `food_quantity` | Quantity the kitchen plans to prepare, in kg and rounded up to a 5 kg increment. |
| `shortage_flag` | `1` if the planned quantity is below simulated demand; otherwise `0`. |

The hidden simulated demand is used only to label shortages. It is not written to the training data, so it cannot leak into either model.

Generate a reproducible dataset with:

```bash
python generate_mess_data.py --out datasets --days 1260 --seed 42
```

`--days` defaults to `1260`, producing `2,520` rows.

## Models and training

`model.py` validates the schema, makes reproducible stratified 60%/20%/20% train/validation/test splits, and saves a single Joblib artifact.

### Food-quantity regression

- Inputs: `students_logged_in`, `weekday`, `dish`, and `meal`.
- Target: `food_quantity`.
- Training rows: only rows with `shortage_flag == 0`, as agreed for this project. These are plans that met simulated demand and therefore provide the cleanest examples for the recommended cooking quantity.
- Preprocessing: numeric features are standardized; `dish` and `meal` are one-hot encoded.
- Experiments: a global-mean `DummyRegressor` baseline, `RandomForestRegressor`, and an ANN (`MLPRegressor`) are evaluated. The baseline is logged for comparison only; the lower-validation-MAE candidate is refit on non-shortage train and validation rows, then saved.
- Evaluation: MAE, RMSE, and R² on the held-out non-shortage test rows.

### Shortage classification

- Inputs: the four regression inputs plus the planned `food_quantity`.
- Target: `shortage_flag`.
- Model: `RandomForestClassifier` with balanced class weights.
- Training rows: all rows, because both shortage and non-shortage examples are needed.
- Evaluation: accuracy, precision, recall, and F1 on the held-out test set.

For simplicity, the classifier is trained on the dataset's planned `food_quantity`. At inference, `/predict` first obtains a regression recommendation and gives that recommendation to the classifier; `/shortage-risk` instead evaluates a quantity supplied by the kitchen.

### Saved artifacts

The training workflow writes these files to `artifacts/`:

- `mess_models.joblib` — selected regression pipeline, classifier pipeline, allowed options, and metrics.
- `versions/mess_models_<version>.joblib` — immutable historical artifact for every training run.
- `model_registry.json` — current model version and the historical version, timestamp, path, selected model, and test metrics for each run.
- `training_metrics.json` — model selection and validation/test metrics.
- `quality_summary.json` — metric-gate result and simple drift flags.
- `evidently_drift_report.json` — Evidently PSI drift report comparing train and test inputs.

## Prefect workflow and quality checks

Run the full pipeline with:

```bash
python flows/training_flow.py
```

It runs the following Prefect tasks in order: data ingestion, schema validation, feature preparation, model training/evaluation, drift and metric checks, and artifact persistence. The flow is sequential because its stages depend on each other. Ingestion, validation, training, ML checks, and artifact persistence have retries. If a task still fails, the flow sends a failure notification when configured and re-raises the original error.

To use alternate paths:

```bash
python flows/training_flow.py \
  --data datasets/mess_dataset.csv \
  --model-out artifacts/mess_models.joblib \
  --output-dir artifacts
```

To enable Discord notifications for this project, paste the raw webhook URL into `DISCORD_WEBHOOK_URL` near the top of `flows/training_flow.py`. The flow posts a success or failure message when the variable is non-empty; otherwise it logs that the notification was skipped. Do not include Markdown brackets or parentheses around the URL.

For a direct model-only run without Prefect:

```bash
python model.py --data datasets/mess_dataset.csv
```

## FastAPI service

Start the service only after `artifacts/mess_models.joblib` exists:

```bash
uvicorn main:app --reload
```

Open `http://127.0.0.1:8000/docs` for interactive Swagger documentation. The API logs model loading, request method/path/status/duration, validation rejections, and unexpected errors. It deliberately does not log request bodies or prediction values.

| Route | Purpose |
| --- | --- |
| `GET /health` | Confirms the service and model artifact are loaded. |
| `GET /metadata` | Returns valid dishes, meals, feature constraints, and saved metrics. |
| `POST /predict` | Recommends a 5 kg-rounded `food_quantity` and estimates shortage risk for that recommendation. |
| `POST /shortage-risk` | Estimates shortage risk for a kitchen-supplied `food_quantity`. |

Example requests:

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"students_logged_in": 1050, "weekday": 3, "dish": "Chicken Handi", "meal": "dinner"}'

curl -X POST http://127.0.0.1:8000/shortage-risk \
  -H "Content-Type: application/json" \
  -d '{"students_logged_in": 1050, "weekday": 3, "dish": "Chicken Handi", "meal": "dinner", "food_quantity": 350}'
```

`food_quantity` must be positive and divisible by 5. Invalid values, weekdays, or dishes return HTTP `422`.

Set `MODEL_PATH` before starting Uvicorn if the artifact is somewhere other than `artifacts/mess_models.joblib`. To roll back to a saved version, point it at the historical artifact listed in `artifacts/model_registry.json`.

```bash
MODEL_PATH=artifacts/versions/mess_models_<version>.joblib uvicorn main:app
```

```powershell
$env:MODEL_PATH = "artifacts\versions\mess_models_<version>.joblib"
uvicorn main:app
```

## Start from a fresh GitHub clone

Use Python 3.12 or 3.13. All commands below must be run from the repository root. Replace `<repository-url>` with the GitHub repository URL.

### Linux (bash/zsh)

```bash
git clone <repository-url>
cd MessPred

python3 --version
python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Create data, train models, then start the API.
python generate_mess_data.py --out datasets
python flows/training_flow.py
uvicorn main:app --reload
```

In a second terminal, activate the same environment and run tests:

```bash
cd MessPred
source .venv/bin/activate
pytest
```

### Windows (PowerShell)

```powershell
git clone <repository-url>
cd MessPred

py --version
py -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Create data, train models, then start the API.
python generate_mess_data.py --out datasets
python flows\training_flow.py
uvicorn main:app --reload
```

If PowerShell blocks activation, run the following once for the current terminal, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Run tests in another activated PowerShell window:

```powershell
cd MessPred
.\.venv\Scripts\Activate.ps1
pytest
```

## Automated tests

Run the test suite with `pytest`. It covers dataset generation and schema validation, model/artifact creation, predictor validation, ML quality checks, and API request/route contracts. The tests create temporary artifacts and do not require the production artifact.

## Repository map

- `frontend/` — HTML, CSS and browser JavaScript served by FastAPI.

- `generate_mess_data.py` — synthetic data generator.
- `model.py` — validation, regression experiments, classifier training, metrics, and serialization.
- `predictor.py` — artifact loading and validated Python inference interface.
- `main.py` — FastAPI application and request schemas.
- `flows/training_flow.py` — Prefect orchestration.
- `ml_checks.py` — data integrity, metric, and drift checks.
- `tests/` — automated tests.
- `requirements.txt` — direct runtime and test dependencies.
