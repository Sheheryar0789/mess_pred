# System & Code Documentation

This document explains how the **University Mess Food Waste Predictor** works end-to-end and walks through every Python module in the repository so a new developer can understand, run, and extend the project.

---

## 1. System Architecture & Data Flow

Rather than predicting food waste directly (which depends heavily on how much the kitchen chose to cook), the system predicts **meal demand** (`qty_eaten_kg`) using only information available *before* cooking, then adds a calibrated safety margin based on historical under-prediction errors.

```text
generate_mess_data.py
   ├──► mess_dataset.csv       (pre-cooking features + observed outcomes)
   ├──► mess_ground_truth.csv  (uncensored true_demand_kg; evaluation only)
   └──► sanity_plots.png       (diagnostic plots)
            │
            ▼
        model.py
   ├── Trains & compares 7 demand regression models
   ├── Simulates cooking recommendations @ 80% / 90% / 95% safety levels
   ├── Trains & evaluates shortage and waste-level classifiers
   └──► mess_model.joblib      (saved RF + ANN + scaler + metadata + val errors)
            │
            ▼
      predictor.py (MessPredictor)
   └── Loads mess_model.joblib → exposes options(), schema(), predict() for API/UI
```

### Key Design Rules
- **No data leakage:** Outcome columns (`students_showed_up`, `qty_eaten_kg`, `waste_kg`, `waste_pct`, `waste_level`, `shortage_flag`) are never used as inputs to demand prediction. For dinner, `lunch_showup_rate_today` is allowed because lunch finishes before dinner is cooked; on lunch rows it is `NaN` (filled with `-1.0`).
- **Censored demand handling:** On shortage days (`shortage_flag == 1`), recorded `qty_eaten_kg` is capped at `qty_cooked_kg`, understating true demand. Regression models train only on `(split == "train") & (shortage_flag == 0)` and are honestly checked against `true_demand_kg` in `mess_ground_truth.csv`.
- **Time-ordered splits:** Splits are grouped by semester (`train` = semesters 1–9, `val` = semester 10, `test` = semesters 11–12), never shuffled randomly. Semester 12 simulates a **regime shift** (a leaner manager and higher veg dish uptake) to test generalization.

---

## 2. Module-by-Module Code Walkthrough

### A. `generate_mess_data.py` — Synthetic Mess Simulator
Generates realistic university mess logs across `n_semesters=12` (Fall 2022 → Spring 2028) for **lunch and dinner**, serving **one dish per meal**.

- **Configuration & Menus (`CONFIG`, `DISHES`, `MENU`):**
  - `CONFIG` controls semester structure (16 weeks, closed on week 8 mid-break and summer/winter breaks), enrolled residents (`~1,200`), attendance rates, weather curves, manager bias (`1.24` mean safety overcook, `1.15` in semester 12), and hidden daily noise.
  - `DISHES` defines 14 Pakistani dishes with `(kg_per_serving, base_uptake, is_non_veg)`:
    - Lunch (7): `lobia`, `white_chana`, `daal`, `kofte`, `daal_chawal`, `haleem`, `sada_polau`.
    - Dinner (7): `chicken_ginger`, `chicken_steam_roast`, `chicken_handi`, `chicken_tikka_brown_rice`, `chicken_fried_savor_rice`, `biryani`, `chicken_kabli_polau`.
  - `MENU` maps weekdays `0..6` to one lunch dish and one dinner dish.
- **Helper Functions:**
  - `build_calendar(cfg, rng)` generates open semester days, days until/since breaks, exam weeks (`7` and `16`), public holidays, and event days. Closed days emit zero rows.
  - `build_weather(start, end, cfg, rng)` creates daily temperature (annual cosine wave + AR(1) noise) and persistent rain, then adds noise to produce `temp_forecast` and `rain_forecast` (models only see forecasts; student behavior follows actual weather).
  - `menu_for(weekday, meal, rng)` applies a 15% random dish swap within the meal pool plus rare surprise `biryani` (5%) or `haleem` (3%) so dish identity isn't strictly tied to weekday.
- **Simulation & History Features:**
  - `simulate(cfg)` runs a two-step attendance process per day:
    1. **Daily login (`students_logged_in`):** Decided once per day for both lunch and dinner based on weekday, holidays, exams, and proximity to breaks.
    2. **Meal show-up (`students_showed_up`):** Drawn from `Binomial(logged_in, p_show)` in logit space using weekday, actual weather, special/chicken dish pull, and hidden factors (`z`, quality dips, outings, local events).
    3. **Dish demand & manager policy:** `n_eat` is drawn from `Binomial(showed, up)` and multiplied by serving weight (`true_kg`). The simulated manager cooks `logged * kg * usual_show * base_up * bias` rounded to `5 kg`, blind to weather and events. If `true_kg > cooked`, `eaten` is capped at `cooked` and `shortage_flag = 1`.
  - `add_history_features(df, cfg)` computes lag features strictly from past rows using `.shift(1)` (`same_meal_eaten_last_week`, `rolling_7d_avg_showup_rate`, `last_same_dish_waste_pct`, `dish_popularity`), assigns `waste_level` (`Low < 12%`, `Medium 12–24%`, `High > 24%`), assigns `split` dynamically (`n_sem - 3`, `n_sem - 2`, last 2), and drops initial warm-up rows with missing lags.
  - `sanity_report` and `make_plots` print validation metrics and save `sanity_plots.png`.

---

### B. `model.py` — Training, Simulation & Export
Runs the full ML training, evaluation, simulation, and serialization pipeline:

1. **Preprocessing (`lines 18–32`):**
   - Loads `mess_dataset.csv`, fills `lunch_showup_rate_today` `NaN`s with `-1`, drops ID/outcome/leakage columns, and one-hot encodes `meal`, `dish`, `season`, `semester`, and `weather_condition`.
2. **Demand Regression (`lines 33–90`):**
   - Compares 7 models on `val` and `test` using MAE, RMSE, and $R^2$:
     - `Dish average (baseline)`
     - `Linear Regression`
     - `Decision Tree` (`min_samples_leaf=10`)
     - `Random Forest` (raw kg target, `300` trees)
     - `RF (ratio target)` — predicts `qty_eaten_kg / students_logged_in`, then multiplies by `students_logged_in` (generalizes better across headcount changes).
     - `ANN (MLP)` — `StandardScaler` + `MLPRegressor(hidden_layer_sizes=(64, 32), early_stopping=True)` predicting `(y / logged) * 100`.
     - `RF + ANN average` — averages `rf_pred` and `ann_pred` (`test MAE = 14.26` kg, `R² = 0.95`; `15.19` kg vs. `true_demand_kg`).
   - Prints top 10 feature importances from `rf_ratio`.
3. **Recommendation Engine & Simulation (`lines 93–116`):**
   - Computes validation residuals `val_err = y[va] - ens_pred[va]`.
   - `recommend(pred, level)` adds `np.quantile(val_err, level)` and rounds up to the nearest `5 kg`.
   - `simulate(cooked, demand)` compares the actual manager (`14.5%` waste, `10.5%` shortage) against the model at `80%`, `90%`, and `95%` safety levels (`Model @ 95%` cuts waste to `11.5%` and shortage to `6.7%`).
4. **Classification & Derived Risk (`lines 118–208`):**
   - Adds `qty_cooked_kg` and `cooked_per_logged` to `Xc` (since shortage and waste depend on the planned cook quantity).
   - Trains `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier` (with `class_weight="balanced"`), and `MLPClassifier` (with 9x oversampling of rare shortage rows for `shortage_flag`) on both `shortage_flag` and `waste_level` (`Low` / `Medium` / `High`).
   - Shows that deriving waste (`qty_cooked_kg - ens_pred`) and shortage risk (`qty_cooked_kg < ens_pred + q80`) from the regression ensemble outperforms or matches direct classifiers (`0.607` vs. `0.45–0.54` test accuracy on `waste_level`).
5. **Artifact Export (`lines 210–222`):**
   - Saves `mess_model.joblib` containing `rf_ratio`, `ann`, `scaler`, `x_columns`, `raw_fields`, `cat_cols`, category `options`, sorted `val_errors`, and waste thresholds (`0.12`, `0.24`).

---

### C. `predictor.py` — Inference Service Layer
Provides a clean Python API (`MessPredictor`) over `mess_model.joblib` so a web framework (e.g., FastAPI) or dashboard can call it directly without touching pandas/sklearn internals:

- `options()` — Returns valid dropdown values for each categorical field (`meal`, `dish`, `season`, `semester`, `weather_condition`), `safety_levels = [0.80, 0.90, 0.95]`, and `default_safety_level = 0.90`.
- `schema()` — Describes every input field (`name`, `type`, `options`, `required`), marking `lunch_showup_rate_today` optional (used for dinner only).
- `predict(inputs, safety_level=0.90, planned_cook_kg=None)`:
  1. `_validate(inputs)` checks required fields, fills `lunch_showup_rate_today = -1.0` for lunch, validates categories and positive `students_logged_in`.
  2. `_encode(row)` one-hot encodes categoricals and reindexes columns to exact training order (`x_columns`).
  3. Runs `rf_ratio` + scaled `ann`, averages them for `predicted_demand_kg`, computes `safety_margin_kg` from `val_errors` at `safety_level`, and rounds `recommended_cook_kg` up to `5 kg`.
  4. If `planned_cook_kg` is provided, returns a `planned` dict with `predicted_waste_kg`, `predicted_waste_pct`, `waste_level`, `shortage_risk`, and `saving_if_recommended_kg`.
- Running `python predictor.py` executes a demo prediction on a sample row from the `test` split.

---

### D. Environment & Other Files
- `.python-version` / `pyproject.toml` / `requirements.txt` — Configures Python `>=3.13` with `pandas`, `numpy`, and `scikit-learn` (`matplotlib` is optional for `--plots` in `generate_mess_data.py`).
- `main.py` — Starter placeholder entrypoint (`Hello from mess-predictor!`) reserved for wiring up the future API/app.

---

## 3. Running the Project

```bash
# 1. Activate environment (Windows PowerShell)
.\venv\Scripts\Activate.ps1

# 2. (Optional) Regenerate synthetic data & sanity plots
python generate_mess_data.py --out . --plots

# 3. Train models, print evaluation tables, and export mess_model.joblib
python model.py

# 4. Run the inference service demo
python predictor.py
```
