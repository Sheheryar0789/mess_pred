# Project State — University Mess Food Waste Predictor

## 1. Goal & Problem Framing
Reduce university mess food waste using ML models covered in class (Linear/Logistic Regression, Decision Trees, Random Forest, ANN/MLP) plus a safety-margin recommendation engine:
- Predict **demand** (`qty_eaten_kg`) from pre-cooking features only (no target/post-meal leakage).
- Predict **waste/shortage risk** (`waste_level`, `shortage_flag`).
- Recommend cooking quantity as `predicted_eaten + validation_error_quantile(safety_level)` and compare simulated waste/shortage against the baseline mess manager.

## 2. Workspace Files & Environment
- **Environment:** Python `>=3.13` (`.python-version`: `3.13`), `pyproject.toml`, `requirements.txt` (`pandas`, `numpy`, `scikit-learn`), local `venv/`.
- `generate_mess_data.py` — Synthetic dataset generator (`CONFIG`, `DISHES`, `MENU`, `simulate`, `add_history_features`, `sanity_report`, `make_plots`).
- `mess_dataset.csv` — Model-visible dataset (41 columns, 2,503 rows).
- `mess_ground_truth.csv` — Evaluation-only hidden truth (`true_demand_kg`, `true_show_prob`, `hidden_daily_z`, `quality_dip`, `surprise_outing`, `local_event`, `temp_actual`, `rain_actual`). Never train on this file.
- `model.py` — Regression training, comparison, feature importance, and ground-truth evaluation script.
- `main.py` — Placeholder entrypoint (`Hello from mess-predictor!`).
- `sanity_plots.png`, `README.md`, `project_state.md`.

## 3. Dataset Snapshot (`generate_mess_data.py`, Seed `42`)
- **Calendar & menu:** 12 semesters (`n_semesters=12`, Fall 2022 → Spring 2028; 1,253 open days; closed on breaks). **1 dish per meal**: 7 lunch dishes (`lobia`, `white_chana`, `daal`, `kofte`, `daal_chawal`, `haleem`, `sada_polau`) and 7 dinner chicken dishes (`chicken_ginger`, `chicken_steam_roast`, `chicken_handi`, `chicken_tikka_brown_rice`, `chicken_fried_savor_rice`, `biryani`, `chicken_kabli_polau`).
- **Splits:** `train` `1,873` rows (semesters 1–9, `120`–`187` per dish) | `val` `210` (semester 10) | `test` `420` (semesters 11–12; semester 12 has a leaner-manager + higher-veg-uptake regime shift).
- **Sanity stats:** Login rate `0.881` weekdays / `0.793` weekends; show-up `0.830` lunch / `0.924` dinner; overall waste `16.7%` (`test` `14.5%`); shortage `4.0%` (`test` `10.5%`); `waste_level` = `Medium` `52.1%`, `Low` `29.2%`, `High` `18.7%`.

## 4. Implemented Modeling & Observed Results (`model.py`)
- **Setup:** Drops all outcome/leakage/ID columns (`row_id`, `date`, `semester_id`, `semester_idx`, `split`, `students_showed_up`, `qty_eaten_kg`, `waste_kg`, `waste_pct`, `waste_level`, `shortage_flag`, `qty_cooked_kg`); fills `lunch_showup_rate_today` NaNs with `-1`; one-hot encodes `meal`, `dish`, `season`, `semester`, `weather_condition`; trains on non-shortage training rows (`shortage_flag == 0`).
- **Demand regression results (`.\venv\Scripts\python.exe model.py`):**

| Model | val MAE | val RMSE | val R² | test MAE | test RMSE | test R² |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dish average (baseline) | 17.01 | 23.01 | 0.93 | 18.77 | 24.59 | 0.91 |
| Linear Regression | 12.72 | 15.74 | 0.97 | 14.64 | 18.36 | 0.95 |
| Decision Tree | 15.91 | 20.03 | 0.94 | 16.99 | 21.22 | 0.93 |
| Random Forest | 13.19 | 16.37 | 0.96 | 15.50 | 19.41 | 0.94 |
| RF (ratio target) | 12.31 | 15.74 | 0.97 | 14.70 | 18.55 | 0.95 |
| ANN (MLP, ratio target) | 13.83 | 17.69 | 0.96 | 15.27 | 19.40 | 0.94 |
| RF + ANN average | 12.54 | 15.98 | 0.96 | 14.26 | 18.18 | 0.95 |

- **Top `rf_ratio` features:** `dish_popularity` (`0.236`), `rolling_7d_avg_showup_rate` (`0.233`), `meal_lunch` (`0.193`), `lunch_showup_rate_today` (`0.138`), `meal_dinner` (`0.132`).
- **Honest evaluation:** Ensemble test MAE vs. recorded `qty_eaten_kg` = `14.26` kg; vs. uncensored `true_demand_kg` = `15.19` kg.

## 5. Changelog
- Configured Pakistani lunch/dinner menus (`white_chana` replacing `chickpeas`), 1 dish per meal, dynamic semester-based splits, and 12 semesters (`2,503` rows).
- Set up Python `3.13` `venv`, `pyproject.toml`, `requirements.txt`, and `main.py`.
- Implemented `model.py` covering 7 regression baselines/models (including ratio-target RF/MLP and RF+ANN ensemble), feature importances, and uncensored ground-truth MAE check.

## 6. Next Steps
1. **Classification models:** Predict `waste_level` and `shortage_flag` (Logistic Regression, Decision Tree, Random Forest, ANN) with accuracy/precision/recall/confusion matrix.
2. **Recommendation & simulation:** Compute validation under-prediction error quantiles (`80%`, `90%`, `95%` safety levels) and simulate test-set waste reduction vs. shortage rate against the baseline manager (evaluated on `true_demand_kg`).
3. **App / Dashboard:** Build manager-facing interface (e.g., Streamlit or `main.py` workflow) taking date, meal, dish, and safety level to output predicted demand, expected waste, and recommended cook kg.
