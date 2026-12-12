# University Mess Food Waste Predictor

An AI course project that forecasts university mess meal demand from pre-cooking data and recommends optimal cooking quantities to reduce food waste without causing shortages.

## How It Works

1. **Generate synthetic mess logs** (`generate_mess_data.py`) — 12 semesters of lunch & dinner data across 14 Pakistani dishes (`1` dish/meal), modeling daily logins, meal show-ups, forecast vs. actual weather, lag features, and an imperfect baseline manager.
2. **Train & simulate** (`model.py`) — Compares 7 regression models for `qty_eaten_kg`, evaluates shortage/waste-level classifiers, simulates quantile-based cooking recommendations on the test split, and exports `mess_model.joblib`.
3. **Serve predictions** (`predictor.py`) — `MessPredictor` loads `mess_model.joblib` and returns demand forecasts, `5 kg`-rounded cooking recommendations, and waste/shortage risk for a planned cook amount.

See [documentation.md](documentation.md) for a full code walkthrough and [project_state.md](project_state.md) for current progress.

## Quickstart

```bash
python -m venv venv
.\venv\Scripts\Activate.ps1          # Windows PowerShell
pip install -r requirements.txt

python generate_mess_data.py --out . --plots   # optional: regenerate data
python model.py                                # train models & save mess_model.joblib
python predictor.py                            # run sample inference
```

## Key Results (`model.py`)

- **Best demand model (`RF + ANN average`):** Test MAE `14.26 kg`, RMSE `18.18 kg`, $R^2 = 0.95$ (`15.19 kg` MAE vs. uncensored `true_demand_kg`).
- **Test-set recommendation simulation (420 meals vs. true demand):**
  - **Manager (actual):** `14.5%` waste (`16,510.8 kg`), `10.5%` shortage
  - **Model @ 95% safety:** `11.5%` waste (`12,770.1 kg`), `6.7%` shortage (reduces both waste and shortage)

## Files

- `generate_mess_data.py` — Synthetic dataset generator (`mess_dataset.csv`, `mess_ground_truth.csv`, `sanity_plots.png`)
- `model.py` — Regression, classification, simulation, and `mess_model.joblib` export
- `predictor.py` — `MessPredictor` inference wrapper for API/UI integration
- `documentation.md` / `project_state.md` — Detailed code guide and project state tracker
- `main.py` — Placeholder app entrypoint
