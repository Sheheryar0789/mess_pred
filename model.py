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
data = pd.read_csv("datasets/mess_dataset.csv", parse_dates=["date"])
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
truth = pd.read_csv("datasets/mess_ground_truth.csv").set_index("row_id")["true_demand_kg"]
true_kg = data["row_id"].map(truth)      # separate Series, not part of X
print("\nEnsemble test MAE vs recorded eaten:", round(mean_absolute_error(y[te], ens_pred[te]), 2))
print("Ensemble test MAE vs true demand:   ", round(mean_absolute_error(true_kg[te], ens_pred[te]), 2))


# ---------- RECOMMENDATION ENGINE ----------
# 1) Safety margin from VALIDATION errors (positive error = model under-predicted)
val_err = y[va] - ens_pred[va]

def recommend(pred, level):
    margin = np.quantile(val_err, level)          # e.g. 90th percentile of under-prediction
    return np.ceil((pred + margin) / 5) * 5       # round up to nearest 5 kg, like a real kitchen

# 2) Simulate a cooking policy against the TRUE demand
def simulate(cooked, demand):
    eaten = np.minimum(cooked, demand)
    waste = cooked - eaten
    return dict(cooked_kg=cooked.sum(),
                waste_kg=waste.sum(),
                waste_pct=100 * waste.sum() / cooked.sum(),
                shortage_pct=100 * (demand > cooked).mean())

demand = true_kg[te]
out = {"Manager (actual)": simulate(data.loc[te, "qty_cooked_kg"], demand)}
for lvl in (0.80, 0.90, 0.95):
    out[f"Model @ {int(lvl * 100)}%"] = simulate(recommend(ens_pred[te], lvl), demand)

print("\nTest-period simulation (vs true demand):")
print(pd.DataFrame(out).T.round(1))

# ---------- CLASSIFIERS: will food run out? (shortage_flag) ----------
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Inputs: same as before + the PLANNED cooking amount (shortage depends on how much is cooked)
Xc = X.copy()
Xc["qty_cooked_kg"] = data["qty_cooked_kg"]
Xc["cooked_per_logged"] = data["qty_cooked_kg"] / logged
yc = data["shortage_flag"]
trc = data.split == "train"            # keep shortage rows now: they ARE the label

scaler_c = StandardScaler().fit(Xc[trc].astype(float))
Xcs = scaler_c.transform(Xc.astype(float))

logr = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xcs[trc.values], yc[trc])
dtc = DecisionTreeClassifier(min_samples_leaf=10, class_weight="balanced", random_state=42).fit(Xc[trc], yc[trc])
rfc = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                             random_state=42, n_jobs=-1).fit(Xc[trc], yc[trc])

# ANN has no class_weight option, so repeat the rare shortage rows 9 times in training
Xa, ya = Xcs[trc.values], yc[trc].values
pos = np.where(ya == 1)[0]
Xa = np.vstack([Xa, np.repeat(Xa[pos], 9, axis=0)])
ya = np.concatenate([ya, np.repeat(ya[pos], 9)])
mlp = MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                    max_iter=1000, random_state=42).fit(Xa, ya)

rows = []
for name, m, scaled in [("Logistic Regression", logr, True), ("Decision Tree", dtc, False),
                        ("Random Forest", rfc, False), ("ANN (MLP)", mlp, True)]:
    for split, mask in (("val", va), ("test", te)):
        A = Xcs[mask.values] if scaled else Xc[mask]
        p = m.predict(A)
        rows.append([name, split, accuracy_score(yc[mask], p),
                     precision_score(yc[mask], p, zero_division=0),
                     recall_score(yc[mask], p, zero_division=0),
                     f1_score(yc[mask], p, zero_division=0)])
print("\nShortage classifiers:")
print(pd.DataFrame(rows, columns=["Model", "split", "accuracy", "precision", "recall", "f1"]).round(2).to_string(index=False))

print("\nNever-shortage baseline accuracy on test:", round(1 - yc[te].mean(), 3))
print("Random Forest confusion matrix on test (rows = actual, cols = predicted):")
print(confusion_matrix(yc[te], rfc.predict(Xc[te])))

margin = np.quantile(val_err, 0.80)
flag = (data["qty_cooked_kg"] < ens_pred + margin).astype(int)
print("Rule-based shortage, test -> precision:", round(precision_score(yc[te], flag[te]), 2),
      "recall:", round(recall_score(yc[te], flag[te]), 2), "F1:", round(f1_score(yc[te], flag[te]), 2))


# ---------- CLASSIFIERS: waste level (Low / Medium / High) ----------
yw = data["waste_level"]
labels = ["Low", "Medium", "High"]

logr_w = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xcs[trc.values], yw[trc])
dtc_w = DecisionTreeClassifier(min_samples_leaf=10, class_weight="balanced", random_state=42).fit(Xc[trc], yw[trc])
rfc_w = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                               random_state=42, n_jobs=-1).fit(Xc[trc], yw[trc])
mlp_w = MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                      max_iter=1000, random_state=42).fit(Xcs[trc.values], yw[trc])

rows = []
for name, m, scaled in [("Logistic Regression", logr_w, True), ("Decision Tree", dtc_w, False),
                        ("Random Forest", rfc_w, False), ("ANN (MLP)", mlp_w, True)]:
    for split, mask in (("val", va), ("test", te)):
        A = Xcs[mask.values] if scaled else Xc[mask]
        p = m.predict(A)
        rows.append([name, split, accuracy_score(yw[mask], p),
                     precision_score(yw[mask], p, average="macro", zero_division=0),
                     recall_score(yw[mask], p, average="macro", zero_division=0),
                     f1_score(yw[mask], p, average="macro", zero_division=0)])
print("\nWaste-level classifiers:")
print(pd.DataFrame(rows, columns=["Model", "split", "accuracy", "precision", "recall", "f1"]).round(2).to_string(index=False))

print("\nMost-common-class baseline accuracy on test:", round(yw[te].value_counts(normalize=True).max(), 3))
print("Random Forest confusion matrix on test (rows = actual, cols = predicted; Low, Medium, High):")
print(confusion_matrix(yw[te], rfc_w.predict(Xc[te]), labels=labels))

# ---------- PREDICTED WASTE (derived from the demand model) ----------
pred_waste_kg = (data["qty_cooked_kg"] - ens_pred).clip(lower=0)
pred_waste_pct = pred_waste_kg / data["qty_cooked_kg"]
pred_level = pd.cut(pred_waste_pct, [-10, 0.12, 0.24, 10],
                    labels=["Low", "Medium", "High"]).astype(str)

for name, mask in (("val", va), ("test", te)):
    print(name, "waste MAE (kg):", round(mean_absolute_error(data.loc[mask, "waste_kg"], pred_waste_kg[mask]), 2),
          "| level accuracy:", round(accuracy_score(yw[mask], pred_level[mask]), 3),
          "| macro F1:", round(f1_score(yw[mask], pred_level[mask], average="macro"), 3))

# ---------- SAVE ARTIFACTS FOR THE API ----------
import joblib
cat_cols = ["meal", "dish", "season", "semester", "weather_condition"]
joblib.dump({
    "rf_ratio": rf_ratio, "ann": ann, "scaler": scaler,
    "x_columns": list(X.columns),
    "raw_fields": list(data.drop(columns=drop).columns),
    "cat_cols": cat_cols,
    "options": {c: sorted(data[c].unique().tolist()) for c in cat_cols},
    "val_errors": np.sort(val_err.values),
    "waste_low": 0.12, "waste_high": 0.24,
}, "mess_model.joblib")
print("saved mess_model.joblib")