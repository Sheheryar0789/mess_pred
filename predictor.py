"""
predictor.py - service layer for the mess food-waste model.
Plain Python in, plain Python out (dicts / floats / strings / bools), so a FastAPI
(or any other) wrapper can call it directly and return the result as JSON.
Requires mess_model.joblib, which model.py writes at the end of a run.
"""
import numpy as np
import pandas as pd
import joblib

SAFETY_LEVELS = [0.80, 0.90, 0.95]
DEFAULT_SAFETY = 0.90
OPTIONAL_FIELDS = {"lunch_showup_rate_today"}      # only known for dinner


class MessPredictor:
    def __init__(self, path="mess_model.joblib"):
        a = joblib.load(path)
        self.rf, self.ann, self.scaler = a["rf_ratio"], a["ann"], a["scaler"]
        self.x_columns, self.fields, self.cat_cols = a["x_columns"], a["raw_fields"], a["cat_cols"]
        self._options, self.val_errors = a["options"], a["val_errors"]
        self.waste_low, self.waste_high = a["waste_low"], a["waste_high"]

    # ---------- for building the frontend form ----------
    def options(self):
        """Dropdown values + safety slider settings."""
        return {**self._options, "safety_levels": SAFETY_LEVELS, "default_safety_level": DEFAULT_SAFETY}

    def schema(self):
        """Every input field the model needs (send these in `inputs`)."""
        return [{"name": f,
                 "type": "category" if f in self.cat_cols else "number",
                 "options": self._options.get(f),
                 "required": f not in OPTIONAL_FIELDS} for f in self.fields]

    # ---------- main call ----------
    def predict(self, inputs, safety_level=DEFAULT_SAFETY, planned_cook_kg=None):
        """
        inputs          dict with every field from schema() (known BEFORE cooking)
        safety_level    0.50-0.99, how sure we want to be of not running short
        planned_cook_kg optional: the amount the kitchen usually cooks; adds a 'planned' block
        Raises ValueError with a readable message on bad input.
        """
        if not 0.5 <= float(safety_level) <= 0.99:
            raise ValueError("safety_level must be between 0.50 and 0.99")
        row = self._validate(inputs)
        X = self._encode(row)
        logged = row["students_logged_in"]

        rf_kg = self.rf.predict(X)[0] * logged
        ann_kg = self.ann.predict(self.scaler.transform(X))[0] / 100 * logged
        demand = float((rf_kg + ann_kg) / 2)

        margin = float(np.quantile(self.val_errors, safety_level))
        recommended = float(np.ceil((demand + margin) / 5) * 5)

        result = {
            "predicted_demand_kg": round(demand, 1),
            "safety_level": float(safety_level),
            "safety_margin_kg": round(margin, 1),
            "recommended_cook_kg": recommended,
            "expected_waste_at_recommended_kg": round(max(recommended - demand, 0), 1),
            "planned": None,
        }
        if planned_cook_kg is not None:
            planned = float(planned_cook_kg)
            if planned <= 0:
                raise ValueError("planned_cook_kg must be positive")
            waste = max(planned - demand, 0)
            pct = waste / planned
            level = "Low" if pct < self.waste_low else ("Medium" if pct < self.waste_high else "High")
            result["planned"] = {
                "cook_kg": planned,
                "predicted_waste_kg": round(waste, 1),
                "predicted_waste_pct": round(100 * pct, 1),
                "waste_level": level,
                "shortage_risk": bool(planned < demand + margin),
                "saving_if_recommended_kg": round(planned - recommended, 1),
            }
        return result

    # ---------- internals ----------
    def _validate(self, inputs):
        row = dict(inputs)
        if row.get("meal") == "lunch" or "lunch_showup_rate_today" not in row:
            row["lunch_showup_rate_today"] = -1.0          # same value used in training
        missing = [f for f in self.fields if f not in row]
        if missing:
            raise ValueError(f"Missing input fields: {missing}")
        for c in self.cat_cols:
            if row[c] not in self._options[c]:
                raise ValueError(f"Invalid {c}: {row[c]!r}. Allowed: {self._options[c]}")
        for f in self.fields:
            if f not in self.cat_cols:
                try:
                    row[f] = float(row[f])
                except (TypeError, ValueError):
                    raise ValueError(f"Field {f} must be a number, got {row[f]!r}")
        if row["students_logged_in"] <= 0:
            raise ValueError("students_logged_in must be positive")
        return {f: row[f] for f in self.fields}

    def _encode(self, row):
        df = pd.get_dummies(pd.DataFrame([row]), columns=self.cat_cols)
        return df.reindex(columns=self.x_columns, fill_value=0).astype(float)


if __name__ == "__main__":
    # demo: take one real test-semester row and print what the API would return
    import json
    d = pd.read_csv("datasets/mess_dataset.csv")
    r = d[d.split == "test"].iloc[100]
    p = MessPredictor()
    inputs = {f: (r[f].item() if hasattr(r[f], "item") else r[f]) for f in p.fields}
    if r["meal"] == "lunch":
        inputs.pop("lunch_showup_rate_today", None)
    print(json.dumps(p.predict(inputs, 0.90, planned_cook_kg=float(r["qty_cooked_kg"])), indent=2))
    print("actual eaten kg:", r["qty_eaten_kg"], "| meal:", r["meal"], "| dish:", r["dish"])