import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score, mean_squared_error


def scores(y_true, pred):
    return (mean_absolute_error(y_true, pred),
            np.sqrt(mean_squared_error(y_true, pred)),
            r2_score(y_true, pred))

results = {}

# ---------- load and prepare ----------
data = pd.read_csv("mess_dataset.csv", parse_dates=["date"])
data["lunch_showup_rate_today"] = data["lunch_showup_rate_today"].fillna(-1)

drop = ["row_id", "date", "semester_id", "semester_idx", "split", "students_showed_up",
        "qty_eaten_kg", "waste_kg", "waste_pct", "waste_level", "shortage_flag", "qty_cooked_kg"]

X = pd.get_dummies(data.drop(columns=drop),
                   columns=["meal", "dish", "season", "semester", "weather_condition"])
y = data["qty_eaten_kg"]
logged = data["students_logged_in"]

tr = (data.split == "train") & (data.shortage_flag == 0)
va, te = data.split == "val", data.split == "test"

# ---------- 1) baseline: average eaten kg per dish ----------
dish_mean = data[tr].groupby("dish")["qty_eaten_kg"].mean()
base = data["dish"].map(dish_mean)
results["Dish average (baseline)"] = [scores(y[m], base[m]) for m in (va, te)]

# ---------- 2) linear regression ----------
lr = LinearRegression().fit(X[tr], y[tr])
results["Linear Regression"] = [scores(y[m], lr.predict(X[m])) for m in (va, te)]

# ---------- 3) decision tree ----------
dt = DecisionTreeRegressor(min_samples_leaf=10, random_state=42).fit(X[tr], y[tr])
results["Decision Tree"] = [scores(y[m], dt.predict(X[m])) for m in (va, te)]

# ---------- 4) random forest ----------
rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=42, n_jobs=-1)
rf.fit(X[tr], y[tr])
results["Random Forest"] = [scores(y[m], rf.predict(X[m])) for m in (va, te)]

# ---------- 5) random forest, ratio target ----------
rf_ratio = RandomForestRegressor(n_estimators=300, min_samples_leaf=5,
                                 random_state=42, n_jobs=-1)
rf_ratio.fit(X[tr], (y / logged)[tr])
rf_pred = rf_ratio.predict(X) * logged
results["RF (ratio target)"] = [scores(y[m], rf_pred[m]) for m in (va, te)]

# ---------- 6) ANN (MLP): scaled inputs, ratio target ----------
scaler = StandardScaler().fit(X[tr].astype(float))      # fit on train only
Xs = scaler.transform(X.astype(float))
ratio = (y / logged) * 100                               # kg per 100 logged-in students

ann = MLPRegressor(hidden_layer_sizes=(64, 32), early_stopping=True,
                   max_iter=1000, random_state=42)
ann.fit(Xs[tr.values], ratio[tr])
ann_pred = ann.predict(Xs) / 100 * logged
results["ANN (MLP)"] = [scores(y[m], ann_pred[m]) for m in (va, te)]

# ---------- 7) ensemble: average of RF (ratio) and ANN ----------
ens_pred = (rf_pred + ann_pred) / 2
results["RF + ANN average"] = [scores(y[m], ens_pred[m]) for m in (va, te)]

# ---------- results table ----------
rows = []
for name, (v, t) in results.items():
    rows.append([name, v[0], v[1], v[2], t[0], t[1], t[2]])
table = pd.DataFrame(rows, columns=["Model", "val_MAE", "val_RMSE", "val_R2",
                                    "test_MAE", "test_RMSE", "test_R2"]).round(2)
print(table.to_string(index=False))

# ---------- feature importance (RF ratio model) ----------
imp = pd.Series(rf_ratio.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop 10 features:")
print(imp.head(10).round(3))

# ---------- honest check against true demand ----------
truth = pd.read_csv("mess_ground_truth.csv").set_index("row_id")["true_demand_kg"]
true_kg = data["row_id"].map(truth)      # separate Series, not part of X
print("\nEnsemble test MAE vs recorded eaten:", round(mean_absolute_error(y[te], ens_pred[te]), 2))
print("Ensemble test MAE vs true demand:   ", round(mean_absolute_error(true_kg[te], ens_pred[te]), 2))