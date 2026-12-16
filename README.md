# University Mess Food Waste Predictor

An AI course project that recommends how much food a university mess should prepare and estimates whether that amount may fall short.

## Run the dashboard

On Windows, start Docker Desktop and run `.\start-dashboard.ps1` in PowerShell to build the API and open the planner automatically after the health check passes.

Start Docker Desktop and run `docker compose up --build -d api` from the repository root. Open [MessPlan](http://localhost:8000/) when `docker compose ps` shows a healthy API. The first build installs dependencies and trains the models. Use `docker compose up --build -d` for the full stack including the [Prefect dashboard](http://localhost:4200/).

The initial example runs a real prediction for 1,050 students eating Biryani. Choose **Recommend quantity** for a suggested batch or **Check a batch** to assess a specific amount in multiples of 5 kg. **Model details** shows saved test metrics. The ten most recent submissions stay in the current browser tab until cleared. See [the walkthrough](documentation.md#dashboard).

## How It Works

1. **Generate synthetic data** (`generate_mess_data.py`) — Writes `students_logged_in`, `weekday`, `dish`, `meal`, `food_quantity`, and `shortage_flag`.
2. **Train models** (`flows/training_flow.py`) — Compares Random Forest and ANN regressors, trains the shortage classifier, evaluates models, and saves artifacts.
3. **Serve predictions** (`main.py`) — FastAPI loads the saved artifact and exposes JSON prediction endpoints.

4. **Plan a meal** (`frontend/`) — FastAPI serves the dashboard at `/` and interactive API documentation at `/docs`.

## Python quickstart

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1          # Windows PowerShell
pip install -r requirements.txt

python generate_mess_data.py --out datasets

# Train, evaluate, run drift checks, and save artifacts
python flows/training_flow.py

# Start the API after training
uvicorn main:app --reload

# Run automated tests
pytest
```

This creates `datasets/mess_dataset.csv`. Use `--days` to set the number of simulated days and `--seed` to reproduce a dataset.

## Files

- `generate_mess_data.py` — Synthetic dataset generator
- `model.py` — Regression and shortage-model training
- `predictor.py` — Validated inference service layer
- `main.py` — FastAPI application
- `flows/training_flow.py` — Prefect training workflow
- `ml_checks.py` / `tests/` — Data, drift, model, and API-contract checks
