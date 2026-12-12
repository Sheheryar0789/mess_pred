#!/usr/bin/env python3
"""Generate synthetic data for mess quantity and shortage prediction models."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_DAYS = 1_260
DEFAULT_SEED = 42
ENROLLED_STUDENTS = 1_200
ROUND_TO_KG = 5

# meal, serving size in kg, and relative popularity
DISHES = {
    "Lobia": ("lunch", 0.22, 0.78),
    "Daal": ("lunch", 0.20, 0.82),
    "Sada Polau": ("lunch", 0.30, 0.88),
    "White Chana": ("lunch", 0.22, 0.81),
    "Kofte": ("lunch", 0.25, 0.91),
    "Daal Chawal": ("lunch", 0.35, 0.89),
    "Haleem": ("lunch", 0.30, 0.94),
    "Biryani": ("dinner", 0.40, 0.97),
    "Chicken Steam Roast": ("dinner", 0.38, 0.93),
    "Chicken Ginger": ("dinner", 0.32, 0.91),
    "Chicken Tikka Brown Rice": ("dinner", 0.36, 0.92),
    "Chicken Handi": ("dinner", 0.32, 0.92),
    "Chicken Kabli Polau": ("dinner", 0.38, 0.95),
    "Chicken Fried Savor Rice": ("dinner", 0.36, 0.90),
}

WEEKDAY_MENU = {
    1: {"lunch": "Lobia", "dinner": "Chicken Ginger"},
    2: {"lunch": "White Chana", "dinner": "Chicken Steam Roast"},
    3: {"lunch": "Daal", "dinner": "Chicken Handi"},
    4: {"lunch": "Kofte", "dinner": "Chicken Tikka Brown Rice"},
    5: {"lunch": "Daal Chawal", "dinner": "Chicken Fried Savor Rice"},
    6: {"lunch": "Haleem", "dinner": "Biryani"},
    7: {"lunch": "Sada Polau", "dinner": "Chicken Kabli Polau"},
}

SIGNUP_RATE = {"lunch": 0.88, "dinner": 0.92}
SHOWUP_RATE = {"lunch": 0.90, "dinner": 0.94}
WEEKDAY_SIGNUP_ADJUSTMENT = {
    1: 0.00, 2: 0.01, 3: 0.01, 4: 0.00, 5: -0.04, 6: -0.10, 7: -0.07,
}
WEEKDAY_SHOWUP_ADJUSTMENT = {
    1: 0.00, 2: 0.00, 3: 0.00, 4: 0.00, 5: -0.02, 6: -0.05, 7: -0.03,
}
OUTPUT_COLUMNS = [
    "students_logged_in",
    "weekday",
    "dish",
    "meal",
    "food_quantity",
    "shortage_flag",
]


def choose_dish(weekday, meal, rng):
    """Use a regular weekly menu with occasional same-meal alternatives."""
    scheduled_dish = WEEKDAY_MENU[weekday][meal]
    if rng.random() < 0.15:
        alternatives = [
            dish for dish, profile in DISHES.items()
            if profile[0] == meal and dish != scheduled_dish
        ]
        return str(rng.choice(alternatives))
    return scheduled_dish


def showup_probability(weekday, meal, dish):
    """Return the expected probability that a logged-in student eats."""
    _, _, popularity = DISHES[dish]
    return float(np.clip(
        SHOWUP_RATE[meal]
        + WEEKDAY_SHOWUP_ADJUSTMENT[weekday]
        + (popularity - 0.85) * 0.25,
        0.70,
        0.98,
    ))


def round_up_to_five(quantity_kg):
    """Kitchen quantities are prepared in 5 kg increments."""
    return int(np.ceil(max(quantity_kg, ROUND_TO_KG) / ROUND_TO_KG) * ROUND_TO_KG)


def simulate_food_quantity(logged_in, weekday, meal, dish, rng):
    """Simulate the kitchen's planned quantity and the resulting shortage label.

    Actual demand is intentionally kept internal. It is used only to create a
    realistic shortage_flag, so neither model can use future information.
    """
    _, serving_kg, _ = DISHES[dish]
    probability = showup_probability(weekday, meal, dish)

    # What really happens after cooking: some logged-in students do not arrive.
    actual_showups = rng.binomial(logged_in, probability)
    actual_demand_kg = actual_showups * serving_kg

    # What the kitchen plans before the meal. Staff estimate attendance with a
    # small safety bias, but normal forecasting error still creates shortages.
    expected_showups = logged_in * probability
    estimated_showups = expected_showups + rng.normal(
        loc=0.02 * logged_in,
        scale=0.035 * logged_in,
    )
    food_quantity = round_up_to_five(estimated_showups * serving_kg)
    shortage_flag = int(food_quantity < actual_demand_kg)
    return food_quantity, shortage_flag


def generate_data(days=DEFAULT_DAYS, seed=DEFAULT_SEED):
    """Create one row per day and meal for both project models."""
    if days < 1:
        raise ValueError("days must be at least 1")

    rng = np.random.default_rng(seed)
    rows = []

    for day_index in range(days):
        weekday = day_index % 7 + 1
        enrolled = max(1, int(round(rng.normal(ENROLLED_STUDENTS, 25))))

        for meal in ("lunch", "dinner"):
            signup_probability = np.clip(
                SIGNUP_RATE[meal] + WEEKDAY_SIGNUP_ADJUSTMENT[weekday],
                0.50,
                0.99,
            )
            logged_in = int(rng.binomial(enrolled, signup_probability))
            dish = choose_dish(weekday, meal, rng)
            food_quantity, shortage_flag = simulate_food_quantity(
                logged_in, weekday, meal, dish, rng
            )

            rows.append({
                "students_logged_in": logged_in,
                "weekday": weekday,
                "dish": dish,
                "meal": meal,
                "food_quantity": food_quantity,
                "shortage_flag": shortage_flag,
            })

    return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)


def main():
    parser = argparse.ArgumentParser(
        description="Generate synthetic mess food-quantity and shortage data."
    )
    parser.add_argument(
        "--out",
        default="datasets",
        help="directory for mess_dataset.csv (default: datasets)",
    )
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "mess_dataset.csv"
    data = generate_data(days=args.days, seed=args.seed)
    data.to_csv(output_path, index=False)
    print(f"Saved {len(data):,} rows to {output_path}")


if __name__ == "__main__":
    main()
