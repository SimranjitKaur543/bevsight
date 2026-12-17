"""
generate_data.py — creates the SAMPLE data used by BevSight.

Real service records and sales data belong to the company, so this script
builds realistic, made-up data that follows patterns a beverage bottler in
Ludhiana would actually see (hot summers sell more, old coolers break more).

Run:  python generate_data.py
Makes: data/cooler_history.csv (2,000 past coolers, with "did it break?" answer)
       data/cooler_fleet.csv   (500 coolers in shops today, answer unknown)
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 17  # fixed seed -> same data every run (reproducible)
rng = np.random.default_rng(SEED)
DATA_DIR = Path(__file__).parent / "data"

# ---------------------------------------------------------------------------
# Ludhiana areas: approximate centre point + how many power cuts per week
# ---------------------------------------------------------------------------
AREAS = {
    "Model Town":          (30.8925, 75.8417, 1.5),
    "Sarabha Nagar":       (30.8848, 75.8146, 1.0),
    "Ghumar Mandi":        (30.9050, 75.8370, 2.0),
    "Dugri":               (30.8606, 75.8364, 2.5),
    "BRS Nagar":           (30.8890, 75.7990, 1.5),
    "Civil Lines":         (30.9120, 75.8420, 1.0),
    "Focal Point":         (30.8890, 75.9050, 4.0),
    "Jamalpur":            (30.9180, 75.9120, 4.5),
    "Haibowal":            (30.9290, 75.8240, 3.5),
    "Shimlapuri":          (30.8790, 75.8770, 4.0),
    "Chandigarh Road":     (30.9100, 75.8920, 3.0),
    "Ferozepur Road":      (30.9010, 75.8070, 2.0),
    "Chaura Bazaar":       (30.9140, 75.8520, 3.0),
    "Giaspura":            (30.8640, 75.8830, 5.0),
}

SHOP_TYPES = {
    # type: (door openings per day range, monthly cold-drink sales range in Rs)
    "Kiryana store":      ((40, 140),  (15_000, 60_000)),
    "Dhaba":              ((80, 260),  (30_000, 120_000)),
    "Sweet shop":         ((60, 200),  (25_000, 90_000)),
    "Cafe / fast food":   ((70, 240),  (25_000, 100_000)),
    "Departmental store": ((120, 380), (50_000, 180_000)),
    "Tea / juice stall":  ((30, 120),  (8_000, 35_000)),
}

MODELS = {
    # model: share of fleet, extra breakdown risk (log-odds)
    "Single door 300 L": (0.55, 0.00),
    "Double door 400 L": (0.30, -0.15),
    "Mini 110 L":        (0.15, 0.30),
}


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def make_coolers(n=2000, first_id=10001):
    area_names = list(AREAS)
    area = rng.choice(area_names, n)
    lat = np.array([AREAS[a][0] for a in area]) + rng.normal(0, 0.006, n)
    lng = np.array([AREAS[a][1] for a in area]) + rng.normal(0, 0.006, n)

    shop_type = rng.choice(list(SHOP_TYPES), n, p=[0.32, 0.14, 0.14, 0.16, 0.10, 0.14])
    door_open = np.array([rng.integers(*SHOP_TYPES[t][0]) for t in shop_type])
    monthly_sales = np.array([rng.integers(*SHOP_TYPES[t][1]) for t in shop_type])
    monthly_sales = (monthly_sales // 500) * 500

    model = rng.choice(list(MODELS), n, p=[m[0] for m in MODELS.values()])
    model_risk = np.array([MODELS[m][1] for m in model])

    # Older coolers: more repairs, warmer inside, more complaints
    age = np.round(rng.gamma(2.2, 1.9, n).clip(0.3, 12), 1)
    repairs = rng.poisson(0.15 + 0.22 * age)
    temp = np.round((3.6 + 0.32 * age + 0.55 * repairs + rng.normal(0, 1.1, n)).clip(2, 15), 1)
    complaints = rng.poisson(0.05 + 0.35 * np.clip(temp - 5, 0, None))
    days_since_service = rng.integers(7, 420, n)
    power_cuts = np.round((np.array([AREAS[a][2] for a in area]) + rng.normal(0, 1, n)).clip(0, 10), 1)
    repair_cost = np.array([rng.integers(1500, 6500, k).sum() if k else 0 for k in repairs])
    repair_cost = (repair_cost // 50) * 50

    # ---- The "true" pattern behind breakdowns (unknown to the model) ----
    # Each factor pushes the chance of a breakdown up. The ML model has to
    # discover these relationships from examples alone.
    # Real machines are not "linear": risk jumps once a cooler passes ~7 years
    # or misses its 6-monthly service, and a warm cooler suffers more in areas
    # with frequent power cuts (compressor restarts).
    score = (
        0.10 * age
        + 0.80 * (age > 7)
        + 0.50 * repairs
        + 0.25 * (temp - 4)
        + 0.06 * np.clip(temp - 7, 0, None) * power_cuts
        + 0.35 * complaints
        + 0.90 * (days_since_service > 180)
        + 0.08 * power_cuts
        + 0.0025 * door_open
        + model_risk
    )
    # choose the intercept so roughly 18% of coolers break down (realistic, imbalanced)
    lo, hi = -20.0, 5.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if sigmoid(score + mid).mean() > 0.18:
            hi = mid
        else:
            lo = mid
    p_break = sigmoid(score + lo)
    broke = rng.binomial(1, p_break)

    df = pd.DataFrame({
        "cooler_id": [f"CL-{first_id + i}" for i in range(n)],
        "area": area,
        "lat": lat.round(5),
        "lng": lng.round(5),
        "shop_type": shop_type,
        "model_type": model,
        "age_years": age,
        "repairs_last_12m": repairs,
        "avg_internal_temp_c": temp,
        "complaints_last_90d": complaints,
        "days_since_service": days_since_service,
        "area_power_cuts_per_week": power_cuts,
        "daily_door_openings": door_open,
        "repair_cost_last_12m": repair_cost,
        "shop_monthly_sales_rs": monthly_sales,
        "broke_down_next_30d": broke,
    })
    return df


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)
    # History: past coolers where we KNOW whether they broke down -> used to train the model
    history = make_coolers(2000, first_id=10001)
    # Fleet: coolers in shops today; the outcome is unknown -> the model predicts it
    fleet = make_coolers(500, first_id=20001).drop(columns="broke_down_next_30d")
    history.to_csv(DATA_DIR / "cooler_history.csv", index=False)
    fleet.to_csv(DATA_DIR / "cooler_fleet.csv", index=False)
    print(f"cooler_history.csv: {len(history):,} past coolers, "
          f"{history.broke_down_next_30d.mean():.1%} broke down within 30 days")
    print(f"cooler_fleet.csv:   {len(fleet):,} coolers in shops today (outcome unknown)")
