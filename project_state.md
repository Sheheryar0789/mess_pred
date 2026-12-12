# Project State — University Mess Food Waste Predictor

## 1. Goal & Current Architecture
Forecast meal demand (`qty_eaten_kg`) from pre-cooking data so the mess can choose an optimal cooking quantity (`predicted_demand + validation_quantile_margin`, rounded up to `5 kg`) instead of overcooking.
Pipeline: `generate_mess_data.py` → `mess_dataset.csv` → `model.py` → `mess_model.joblib` → `predictor.py` (`MessPredictor` API service).

## 2. Workspace Files
- `generate_mess_data.py` — 12-semester synthetic mess simulator (`CONFIG`, `DISHES`, `MENU`).
- `mess_dataset.csv` / `mess_ground_truth.csv` — `2,503` rows (`41` cols); ground truth (`true_demand_kg`) is evaluation-only.
- `model.py` — Trains 7 demand regressors, simulates test-period recommendations, trains shortage & waste-level classifiers, and exports `mess_model.joblib`.
- `predictor.py` — `MessPredictor` class (`options()`, `schema()`, `predict()`) loading `mess_model.joblib` for API/UI integration.
- `documentation.md` — Detailed system & code guide for handoff.
- `main.py`, `pyproject.toml`, `requirements.txt`, `.python-version`, `sanity_plots.png`, `README.md`, `.gitignore`.

## 3. Dataset Snapshot (Seed `42`)
- **Scope:** 12 semesters (`Fall 2022` → `Spring 2028`, `1,253` open days), 1 dish per meal across 14 Pakistani dishes (`7` lunch, `7` dinner; `white_chana` included).
- **Splits:** `train` `1,873` rows (semesters 1–9) | `val` `210` (sem. 10) | `test` `420` (sem. 11–12; sem. 12 has leaner-manager + higher-veg regime shift).
- **Sanity stats:** Overall waste `16.7%` (`4.0%` shortage); lunch/dinner show-up `0.830` / `0.924`; `waste_level` `Medium 52.1%`, `Low 29.2%`, `High 18.7%`.

## 4. Observed Results (`.\venv\Scripts\python.exe model.py`)
- **Demand regression (trained on non-shortage `train` rows):**
  - `Dish average (baseline)`: test MAE `18.77`, RMSE `24.59`, $R^2$ `0.91`
  - `Linear Regression`: test MAE `14.64`, RMSE `18.36`, $R^2$ `0.95`
  - `Decision Tree`: test MAE `16.99`, RMSE `21.22`, $R^2$ `0.93`
  - `Random Forest` / `RF (ratio target)`: test MAE `15.50` / `14.70`, $R^2$ `0.94` / `0.95`
  - `ANN (MLP, ratio target)`: test MAE `15.27`, RMSE `19.40`, $R^2$ `0.94`
  - `RF + ANN average` (deployed in `mess_model.joblib`): val MAE `12.54` ($R^2$ `0.96`), **test MAE `14.26`**, RMSE `18.18`, $R^2$ `0.95` (`15.19` kg MAE vs. uncensored `true_demand_kg`).
- **Top `rf_ratio` features:** `dish_popularity` (`0.236`), `rolling_7d_avg_showup_rate` (`0.233`), `meal_lunch` (`0.193`), `lunch_showup_rate_today` (`0.138`), `meal_dinner` (`0.132`).
- **Test-period recommendation simulation (vs. `true_demand_kg`, `420` meals):**
  - `Manager (actual)`: `114,030.0` kg cooked, `16,510.8` kg waste (`14.5%`), `10.5%` shortage
  - `Model @ 80%`: `104,575.0` kg cooked, `7,498.2` kg waste (`7.2%`), `21.0%` shortage
  - `Model @ 90%`: `107,340.0` kg cooked, `9,798.6` kg waste (`9.1%`), `13.8%` shortage
  - **`Model @ 95%`**: `110,640.0` kg cooked, `12,770.1` kg waste (**`11.5%`**), **`6.7%` shortage** (beats manager on both waste and shortage)
- **Classification & derived risk:**
  - `shortage_flag`: `Logistic Regression` test recall `0.84` (`F1 = 0.40`); `Random Forest` precision `0.42` / recall `0.11` (`F1 = 0.18`); rule-based `qty_cooked_kg < ens_pred + q80` achieves precision `0.38`, recall `0.45`, `F1 = 0.41`.
  - `waste_level`: direct classifiers reach `0.45–0.54` test accuracy (`most-common-class` `0.462`); deriving `waste_level` from `qty_cooked_kg - ens_pred` reaches **`0.607` test accuracy** (`0.533` macro F1, `14.0` kg waste MAE).
- **Inference service (`predictor.py`):** Verified `MessPredictor` loads `mess_model.joblib` and returns structured demand, recommendation, and planned-cook comparison JSON.

## 5. Next Steps
1. Build a FastAPI backend around `MessPredictor` (`predictor.py`) and connect a frontend dashboard (replacing placeholder `main.py`).
2. Add model/API unit tests or calibration tooling if real mess logs become available.
