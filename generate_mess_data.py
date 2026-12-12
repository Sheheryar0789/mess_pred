#!/usr/bin/env python3
"""
Synthetic university-mess dataset generator (lunch + dinner).

Outputs (in --out directory):
  mess_dataset.csv       -> what the ML models are allowed to see
  mess_ground_truth.csv  -> hidden truth (uncensored demand, hidden factors); NEVER train on this

One row = date x meal x dish.
Run:  python generate_mess_data.py --out datasets --plots
"""
import argparse
import os
from datetime import date, timedelta

import numpy as np
import pandas as pd

# =====================================================================
# CONFIG - tweak everything here
# =====================================================================
CONFIG = dict(
    seed=42,
    start_year=2022,           # Fall 2022 -> Spring 2028 (12 semesters)
    n_semesters=12,
    weeks_per_semester=16,
    mid_break_week=8,          # mess closed this week
    midterm_week=7,
    final_week=16,
    enrolled_base=1200,        # residents; varies +-30 per semester
    base_login_rate=0.90,
    base_show={"lunch": 0.84, "dinner": 0.91},   # P(show up | logged in) on a normal day
    n_holidays_per_sem=3,
    n_events_per_sem=3,
    # weather
    temp_mean=22.0, temp_amp=12.0, temp_peak_doy=180,
    cold_below=12.0, hot_above=30.0,
    rain_prob_by_month=[0.08, 0.10, 0.12, 0.10, 0.08, 0.10, 0.25, 0.28, 0.15, 0.06, 0.05, 0.07],
    rain_persist=0.5,          # P(rain tomorrow | rain today)
    rain_cooling=2.5,          # deg C drop on rainy days
    forecast_temp_sd=1.5,
    forecast_rain_accuracy=0.80,
    # manager policy
    mgr_bias_mean=1.24, mgr_bias_sd=0.06, mgr_dish_noise_sd=0.04,
    mgr_usual_show={"lunch": 0.84, "dinner": 0.91},
    mgr_weekend_lunch_factor=0.95,
    round_to_kg=5,
    # hidden randomness
    hidden_daily_sd=0.20,
    p_quality_dip=0.03, p_surprise_outing=0.04, p_local_event=0.03,
    # regime shift in the final semester (new, leaner manager + better veg dishes)
    regime_shift=True, shift_mgr_bias_mean=1.15, shift_veg_uptake_bonus=0.08,
    # waste level thresholds (waste / cooked)
    waste_low=0.12, waste_high=0.24,
    warmup_drop=True,
)

# dish: (kg per serving, base uptake among those who show up, is_non_veg)
# Lunch = mostly veg Pakistani staples; dinner = mostly chicken.
DISHES = {
    # lunch (mostly veg)
    "lobia": (0.22, 0.55, 0),                    # beans
    "daal": (0.20, 0.60, 0),                     # lentils
    "sada_polau": (0.30, 0.72, 0),               # plain polau (no chicken)
    "white_chana": (0.22, 0.58, 0),              # white chana
    "kofte": (0.25, 0.82, 1),                    # meatball curry
    "daal_chawal": (0.35, 0.78, 0),              # red lentils + white rice
    "haleem": (0.30, 0.88, 1),                   # wheat + meat stew
    # dinner (mostly chicken)
    "biryani": (0.40, 0.92, 1),
    "chicken_steam_roast": (0.38, 0.88, 1),      # steam roast with rice
    "chicken_ginger": (0.32, 0.85, 1),           # ginger chicken curry
    "chicken_tikka_brown_rice": (0.36, 0.87, 1),
    "chicken_handi": (0.32, 0.86, 1),            # white chicken handi
    "chicken_kabli_polau": (0.38, 0.90, 1),
    "chicken_fried_savor_rice": (0.36, 0.84, 1), # fried chicken + savory rice
}
LUNCH_SWAP = ("lobia", "daal", "white_chana", "kofte", "haleem", "daal_chawal", "sada_polau")
DINNER_SWAP = ("biryani", "chicken_steam_roast", "chicken_ginger", "chicken_tikka_brown_rice",
               "chicken_handi", "chicken_kabli_polau", "chicken_fried_savor_rice")
SPECIAL_DISHES = {"biryani", "haleem", "chicken_kabli_polau"}  # pull extra show-ups

# weekday (0=Mon) -> (lunch dish, dinner dish): one dish per meal
MENU = {
    0: (["lobia"], ["chicken_ginger"]),
    1: (["white_chana"], ["chicken_steam_roast"]),
    2: (["daal"], ["chicken_handi"]),
    3: (["kofte"], ["chicken_tikka_brown_rice"]),
    4: (["daal_chawal"], ["chicken_fried_savor_rice"]),
    5: (["haleem"], ["biryani"]),
    6: (["sada_polau"], ["chicken_kabli_polau"]),
}

LOGIN_WEEKDAY_ADJ = {0: 0.0, 1: 0.0, 2: 0.0, 3: -0.01, 4: -0.05, 5: -0.12, 6: -0.07}

# show-up logit effect by ACTUAL weather: (band, rain) -> (lunch, dinner)
WEATHER_SHOW = {
    ("hot", False): (-0.35, -0.05),
    ("hot", True): (0.10, 0.10),
    ("mild", False): (0.0, 0.0),
    ("mild", True): (0.25, 0.20),
    ("cold", False): (0.10, 0.25),
    ("cold", True): (0.45, 0.50),
}
# show-up logit effect by weekday: (lunch, dinner)
WEEKDAY_SHOW = {0: (0, 0), 1: (0, 0), 2: (0, 0), 3: (0, 0),
                4: (-0.05, -0.05), 5: (-0.25, -0.10), 6: (-0.30, 0.20)}

# dish uptake shifts (additive) by actual weather
DISH_BAND_EFFECT = {
    "hot": {
        "lobia": 0.02, "daal": -0.04, "sada_polau": -0.03, "white_chana": 0.03,
        "kofte": -0.02, "daal_chawal": -0.03, "haleem": -0.06,
        "biryani": -0.02, "chicken_steam_roast": -0.02, "chicken_ginger": 0.01,
        "chicken_tikka_brown_rice": 0.02, "chicken_handi": -0.01,
        "chicken_kabli_polau": -0.03, "chicken_fried_savor_rice": -0.01,
    },
    "cold": {
        "lobia": 0.02, "daal": 0.06, "sada_polau": 0.02, "white_chana": 0.01,
        "kofte": 0.04, "daal_chawal": 0.04, "haleem": 0.08,
        "biryani": 0.04, "chicken_steam_roast": 0.05, "chicken_ginger": 0.04,
        "chicken_tikka_brown_rice": 0.02, "chicken_handi": 0.05,
        "chicken_kabli_polau": 0.04, "chicken_fried_savor_rice": 0.03,
    },
    "mild": {},
}
DISH_RAIN_EFFECT = {
    "daal": 0.03, "haleem": 0.05, "daal_chawal": 0.03, "kofte": 0.02,
    "biryani": 0.03, "chicken_handi": 0.03, "chicken_ginger": 0.02,
    "chicken_steam_roast": 0.02,
}


def logit(p):
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def band_of(temp, cfg):
    return "cold" if temp < cfg["cold_below"] else ("hot" if temp > cfg["hot_above"] else "mild")


def season_of(month):
    if month in (12, 1, 2):
        return "winter"
    if month in (3, 4):
        return "spring"
    if month in (5, 6, 7, 8, 9):
        return "summer"
    return "autumn"


# =====================================================================
# 1. Academic calendar (closed days produce NO rows)
# =====================================================================
def next_weekday_on_or_after(d, weekday=0):
    return d + timedelta(days=(weekday - d.weekday()) % 7)


def build_calendar(cfg, rng):
    rows = []
    W = cfg["weeks_per_semester"]
    for i in range(cfg["n_semesters"]):
        year = cfg["start_year"] + i // 2
        if i % 2 == 0:
            name, start = "Fall", next_weekday_on_or_after(date(year, 8, 22))
        else:
            name, start = "Spring", next_weekday_on_or_after(date(year + 1, 1, 16))
        enrolled = cfg["enrolled_base"] + int(rng.integers(-30, 31))
        break_start = start + timedelta(weeks=cfg["mid_break_week"] - 1)
        sem_end = start + timedelta(weeks=W)  # first closed day after semester

        sem_days = []
        for w in range(1, W + 1):
            if w == cfg["mid_break_week"]:
                continue
            for d in range(7):
                dt = start + timedelta(weeks=w - 1, days=d)
                if w < cfg["mid_break_week"]:
                    until, since = (break_start - dt).days, (dt - start).days + 1
                else:
                    until = (sem_end - dt).days
                    since = (dt - (break_start + timedelta(weeks=1))).days + 1
                sem_days.append(dict(
                    date=dt, semester_idx=i + 1, semester=name, semester_id=f"{name}{start.year}",
                    week_of_semester=w, enrolled=enrolled,
                    days_until_break=until, days_since_break=since,
                    is_first_week=int(w == 1), is_last_week=int(w == W),
                    is_exam_week=int(w in (cfg["midterm_week"], cfg["final_week"])),
                ))
        df = pd.DataFrame(sem_days)
        # public holidays (weekdays, mid-semester) and fest/event days
        cand = df[(df.week_of_semester.between(2, W - 1)) & (df.is_exam_week == 0)
                  & (df.date.map(lambda d: d.weekday()) < 5)]
        hol = set(rng.choice(cand.date.values, cfg["n_holidays_per_sem"], replace=False))
        cand2 = df[(df.week_of_semester.between(3, W - 2)) & (~df.date.isin(hol))]
        ev = set(rng.choice(cand2.date.values, cfg["n_events_per_sem"], replace=False))
        df["is_holiday"] = df.date.isin(hol).astype(int)
        df["is_event_day"] = df.date.isin(ev).astype(int)
        df["is_long_weekend"] = ((df.is_holiday == 1) & df.date.map(lambda d: d.weekday() in (0, 4))).astype(int)
        rows.append(df)
    cal = pd.concat(rows, ignore_index=True)
    cal["date"] = pd.to_datetime(cal["date"])
    return cal


# =====================================================================
# 2. Weather (actual vs forecast)
# =====================================================================
def build_weather(start, end, cfg, rng):
    dates = pd.date_range(start, end)
    n = len(dates)
    doy = dates.dayofyear.values
    seasonal = cfg["temp_mean"] + cfg["temp_amp"] * np.cos(2 * np.pi * (doy - cfg["temp_peak_doy"]) / 365)
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.7 * noise[t - 1] + rng.normal(0, 2.0)
    rain = np.zeros(n, dtype=bool)
    pr = cfg["rain_persist"]
    for t in range(n):
        b = cfg["rain_prob_by_month"][dates[t].month - 1]
        p = pr if (t > 0 and rain[t - 1]) else b * (1 - pr) / (1 - b)  # keeps long-run rate ~ b
        rain[t] = rng.random() < p
    temp = seasonal + noise - cfg["rain_cooling"] * rain
    f_temp = temp + rng.normal(0, cfg["forecast_temp_sd"], n)
    f_rain = np.where(rng.random(n) < cfg["forecast_rain_accuracy"], rain, ~rain)
    return pd.DataFrame(dict(date=dates, temp_actual=temp, rain_actual=rain.astype(int),
                             temp_forecast=f_temp, rain_forecast=f_rain.astype(int)))


# =====================================================================
# 3. Menu
# =====================================================================
def menu_for(weekday, meal, rng):
    dishes = list(MENU[weekday][0 if meal == "lunch" else 1])
    pool = LUNCH_SWAP if meal == "lunch" else DINNER_SWAP
    # random menu variation (~15% swap) + occasional surprise special
    if rng.random() < 0.15:
        alt = [d for d in pool if d not in dishes]
        if alt:
            dishes[0] = rng.choice(alt)
    if meal == "dinner" and "biryani" not in dishes and rng.random() < 0.05:
        dishes[0] = "biryani"
    if meal == "lunch" and "haleem" not in dishes and rng.random() < 0.03:
        dishes[0] = "haleem"
    return dishes


# =====================================================================
# 4. Main simulation
# =====================================================================
def simulate(cfg):
    rng = np.random.default_rng(cfg["seed"])
    cal = build_calendar(cfg, rng)
    wx = build_weather(cal.date.min(), cal.date.max(), cfg, rng)
    cal = cal.merge(wx, on="date", how="left")

    recs, truth = [], []
    last_sem = cfg["n_semesters"]

    for r in cal.itertuples(index=False):
        wd = r.date.weekday()
        shifted = cfg["regime_shift"] and r.semester_idx == last_sem

        # ---- Step 1: daily login (decided BEFORE cooking, covers lunch + dinner)
        lr = cfg["base_login_rate"] + LOGIN_WEEKDAY_ADJ[wd]
        if r.is_holiday: lr -= 0.12
        if r.is_long_weekend: lr -= 0.08
        if r.is_event_day: lr -= 0.03
        if r.is_exam_week: lr += 0.04
        if r.days_until_break <= 1: lr -= 0.14
        elif r.days_until_break == 2: lr -= 0.10
        elif r.days_until_break == 3: lr -= 0.08
        elif r.days_until_break <= 5: lr -= 0.03
        if r.days_since_break <= 2: lr -= 0.04
        lr = float(np.clip(lr + rng.normal(0, 0.025), 0.5, 0.98))
        logged = int(round(r.enrolled * lr))

        # ---- hidden daily factors (never exposed as features)
        z = rng.normal()                                   # shared mood factor
        quality_dip = rng.random() < cfg["p_quality_dip"]
        outing = rng.random() < cfg["p_surprise_outing"]
        local_event = rng.random() < cfg["p_local_event"]

        # ---- actual weather drives behaviour; forecast is what the manager/model sees
        band_a = band_of(r.temp_actual, cfg)
        rain_a = bool(r.rain_actual)
        band_f = band_of(r.temp_forecast, cfg)
        cond_f = f"{band_f}_{'rain' if r.rain_forecast else 'dry'}"

        lunch_rate_today = np.nan
        for mi, meal in enumerate(("lunch", "dinner")):
            dishes = menu_for(wd, meal, rng)
            is_special = any(d in SPECIAL_DISHES for d in dishes)
            has_chicken = any(DISHES[d][2] == 1 for d in dishes)
            x = logit(cfg["base_show"][meal])
            x += WEEKDAY_SHOW[wd][mi] + WEATHER_SHOW[(band_a, rain_a)][mi]
            if r.is_event_day: x -= 0.25 if meal == "lunch" else 0.20
            if r.is_exam_week: x += -0.10 if meal == "lunch" else 0.15
            if r.is_holiday and meal == "lunch": x -= 0.10
            if is_special: x += 0.25
            elif has_chicken: x += 0.10
            if quality_dip: x -= 0.40
            if outing and meal == "lunch": x -= 0.35
            if local_event and meal == "dinner": x -= 0.30
            x += cfg["hidden_daily_sd"] * z + rng.normal(0, 0.10)
            p_show = float(sigmoid(x))
            showed = int(rng.binomial(logged, p_show))
            show_rate = showed / logged

            bias = rng.normal(cfg["shift_mgr_bias_mean"] if shifted else cfg["mgr_bias_mean"],
                              cfg["mgr_bias_sd"])
            for dish in dishes:
                kg, base_up, nonveg = DISHES[dish]
                up = base_up + DISH_BAND_EFFECT[band_a].get(dish, 0.0)
                if rain_a: up += DISH_RAIN_EFFECT.get(dish, 0.0)
                # leaner manager + improved veg recipe in final semester
                if shifted and dish in ("lobia", "white_chana", "daal"):
                    up += cfg["shift_veg_uptake_bonus"]
                up = float(np.clip(up + rng.normal(0, 0.03), 0.05, 0.98))
                n_eat = int(rng.binomial(showed, up))
                true_kg = n_eat * kg * rng.normal(1.0, 0.04)

                # simulated manager: logged-in x usual rate x safety bias; blind to weather/events
                usual_show = cfg["mgr_usual_show"][meal]
                if meal == "lunch" and wd >= 5: usual_show *= cfg["mgr_weekend_lunch_factor"]
                cooked = logged * kg * usual_show * base_up * bias * rng.normal(1.0, cfg["mgr_dish_noise_sd"])
                q = cfg["round_to_kg"]
                cooked = max(q, round(cooked / q) * q)

                eaten = min(true_kg, cooked)
                short = int(true_kg > cooked)
                waste = cooked - eaten
                rid = len(recs)
                recs.append(dict(
                    row_id=rid, date=r.date, semester_id=r.semester_id, semester_idx=r.semester_idx,
                    weekday=wd, is_weekend=int(wd >= 5), month=r.date.month, semester=r.semester,
                    season=season_of(r.date.month), week_of_semester=r.week_of_semester,
                    is_holiday=r.is_holiday, is_long_weekend=r.is_long_weekend,
                    is_exam_week=r.is_exam_week, is_event_day=r.is_event_day,
                    days_until_break=r.days_until_break, days_since_break=r.days_since_break,
                    is_first_week=r.is_first_week, is_last_week=r.is_last_week,
                    meal=meal, dish=dish, is_non_veg=nonveg, is_special_day=int(is_special),
                    temp_forecast=round(r.temp_forecast, 1), rain_forecast=r.rain_forecast,
                    weather_condition=cond_f,
                    enrolled=r.enrolled, students_logged_in=logged, login_rate=round(lr, 4),
                    lunch_showup_rate_today=np.nan,   # filled below for dinner rows
                    qty_cooked_kg=cooked,
                    students_showed_up=showed, qty_eaten_kg=round(eaten, 1),
                    waste_kg=round(waste, 1), shortage_flag=short,
                    _show_rate=show_rate, _kg=kg, _meal_idx=mi,
                ))
                truth.append(dict(row_id=rid, true_demand_kg=round(true_kg, 1),
                                  true_show_prob=round(p_show, 4), hidden_daily_z=round(z, 3),
                                  quality_dip=int(quality_dip), surprise_outing=int(outing),
                                  local_event=int(local_event),
                                  temp_actual=round(r.temp_actual, 1), rain_actual=r.rain_actual))
            if meal == "lunch":
                lunch_rate_today = show_rate
            # tag this meal's rows with lunch rate (dinner only)
            if meal == "dinner":
                for rec in recs[-len(dishes):]:
                    rec["lunch_showup_rate_today"] = round(lunch_rate_today, 4)

    df = pd.DataFrame(recs)
    gt = pd.DataFrame(truth)
    return add_history_features(df, cfg), gt


# =====================================================================
# 5. History features (computed from PAST data only -> no leakage)
# =====================================================================
def add_history_features(df, cfg):
    df = df.sort_values(["date", "_meal_idx", "row_id"]).reset_index(drop=True)

    # meal-level table
    m = (df.groupby(["date", "meal", "weekday", "_meal_idx"], as_index=False)
           .agg(eaten_total=("qty_eaten_kg", "sum"), show_rate=("_show_rate", "first")))
    m = m.sort_values(["date", "_meal_idx"])
    m["same_meal_eaten_last_week"] = m.groupby(["meal", "weekday"])["eaten_total"].shift(1)
    m["rolling_7d_avg_showup_rate"] = (m.groupby("meal")["show_rate"]
                                        .transform(lambda s: s.shift(1).rolling(7, min_periods=7).mean()))
    df = df.merge(m[["date", "meal", "same_meal_eaten_last_week", "rolling_7d_avg_showup_rate"]],
                  on=["date", "meal"], how="left")
    df = df.sort_values(["date", "_meal_idx", "row_id"]).reset_index(drop=True)

    # dish-level
    df["_waste_pct"] = df.waste_kg / df.qty_cooked_kg
    df["_obs_uptake"] = (df.qty_eaten_kg / df._kg) / df.students_showed_up.clip(lower=1)
    df["last_same_dish_waste_pct"] = df.groupby(["meal", "dish"])["_waste_pct"].shift(1)
    df["dish_popularity"] = df.groupby("dish")["_obs_uptake"].transform(lambda s: s.shift(1).expanding().mean())

    # targets
    df["waste_pct"] = df._waste_pct.round(4)
    df["waste_level"] = pd.cut(df._waste_pct, [-1, cfg["waste_low"], cfg["waste_high"], 10],
                               labels=["Low", "Medium", "High"]).astype(str)
    n_sem = cfg["n_semesters"]
    df["split"] = np.where(df.semester_idx <= n_sem - 3, "train",
                           np.where(df.semester_idx == n_sem - 2, "val", "test"))

    if cfg["warmup_drop"]:
        lag_cols = ["same_meal_eaten_last_week", "rolling_7d_avg_showup_rate",
                    "last_same_dish_waste_pct", "dish_popularity"]
        df = df.dropna(subset=lag_cols)
    df = df.drop(columns=[c for c in df.columns if c.startswith("_")])
    for c in ("rolling_7d_avg_showup_rate", "last_same_dish_waste_pct", "dish_popularity"):
        df[c] = df[c].round(4)
    df["same_meal_eaten_last_week"] = df["same_meal_eaten_last_week"].round(1)
    return df.reset_index(drop=True)


# =====================================================================
# 6. Sanity checks
# =====================================================================
def sanity_report(df, gt):
    print("\n================ SANITY REPORT ================")
    print(f"Rows: {len(df):,} | Dates: {df.date.min().date()} -> {df.date.max().date()} "
          f"| Open days: {df.date.nunique()}")
    print(f"Rows per split:\n{df.split.value_counts().to_string()}")
    day = df.drop_duplicates("date")
    print(f"\nLogin rate  weekdays: {day[day.is_weekend==0].login_rate.mean():.3f} | "
          f"weekends: {day[day.is_weekend==1].login_rate.mean():.3f}   (target ~0.75-0.95 weekdays, lower weekends)")
    meal = df.drop_duplicates(["date", "meal"]).copy()
    meal["sr"] = meal.students_showed_up / meal.students_logged_in
    print("Show-up | logged-in by meal:\n" + meal.groupby("meal").sr.mean().round(3).to_string()
          + "\n   (target lunch ~0.80-0.88, dinner ~0.88-0.93)")
    print(f"\nOverall waste % of cooked: {df.waste_kg.sum() / df.qty_cooked_kg.sum():.1%}   (target 15-25%)")
    print(f"Shortage rate (dish rows): {df.shortage_flag.mean():.1%}   (target ~3-8%)")
    print("Waste level distribution:\n" + df.waste_level.value_counts(normalize=True).round(3).to_string())
    print("\nWaste % and shortage by split:")
    print(df.groupby("split").apply(lambda g: pd.Series(
        dict(waste_pct=g.waste_kg.sum() / g.qty_cooked_kg.sum(), shortage=g.shortage_flag.mean()))).round(3).to_string())
    print("\nAvg show-up rate by forecast weather (lunch):")
    print(meal[meal.meal == "lunch"].merge(df[["row_id", "weather_condition"]].drop_duplicates("row_id"),
          left_on="row_id", right_on="row_id").groupby("weather_condition_x").sr.mean().round(3).to_string()
          if False else
          meal[meal.meal == "lunch"].groupby("weather_condition").sr.mean().round(3).to_string())
    print("\nMissing values:\n" + df.isna().sum()[lambda s: s > 0].to_string())
    print("===============================================\n")


def make_plots(df, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping plots")
        return
    meal = df.drop_duplicates(["date", "meal"]).copy()
    meal["sr"] = meal.students_showed_up / meal.students_logged_in
    fig, ax = plt.subplots(2, 2, figsize=(13, 8))
    day = df.drop_duplicates("date").set_index("date")
    ax[0, 0].plot(day.index, day.students_logged_in, lw=0.6)
    ax[0, 0].set_title("Students logged in (gaps = closed mess)")
    meal.groupby("weekday").sr.mean().plot.bar(ax=ax[0, 1], title="Avg show-up rate by weekday (0=Mon)")
    meal.groupby("weather_condition").sr.mean().sort_values().plot.barh(ax=ax[1, 0], title="Show-up rate by forecast weather")
    df.waste_pct.hist(bins=40, ax=ax[1, 1]); ax[1, 1].set_title("Waste % of cooked (per dish row)")
    plt.tight_layout()
    path = os.path.join(out, "sanity_plots.png")
    plt.savefig(path, dpi=120)
    print(f"Saved {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="datasets")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args()
    if a.seed is not None:
        CONFIG["seed"] = a.seed
    os.makedirs(a.out, exist_ok=True)

    data, truth = simulate(CONFIG)
    truth = truth[truth.row_id.isin(data.row_id)]
    data.to_csv(os.path.join(a.out, "mess_dataset.csv"), index=False)
    truth.to_csv(os.path.join(a.out, "mess_ground_truth.csv"), index=False)
    print(f"Saved mess_dataset.csv ({len(data):,} rows) and mess_ground_truth.csv in '{a.out}'")
    sanity_report(data, truth)
    if a.plots:
        make_plots(data, a.out)
