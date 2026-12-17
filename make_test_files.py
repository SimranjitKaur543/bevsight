"""
make_test_files.py: creates CSV files for trying the "Upload your list" tab.

Run:  python make_test_files.py
Output folder: test_files/   (see test_files/README.md for what each file should show)

All files are SAMPLE data, made with the same generator as generate_data.py
but a different seed, so they are new coolers the model has never seen.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import generate_data as gd

OUT = Path(__file__).parent / "test_files"
gd.rng = np.random.default_rng(2027)      # different seed -> brand-new coolers

# Same column order as the "Download a template" button on Cooler Risk -> Upload your list
TEMPLATE_COLS = ["cooler_id", "area", "shop_type", "age_years", "repairs_last_12m",
                 "avg_internal_temp_c", "complaints_last_90d", "days_since_service",
                 "area_power_cuts_per_week", "daily_door_openings", "model_type",
                 "repair_cost_last_12m", "shop_monthly_sales_rs"]

UPLOAD_COLS = ["cooler_id", "area", "shop_type", "model_type", "age_years", "repairs_last_12m",
               "avg_internal_temp_c", "complaints_last_90d", "days_since_service",
               "area_power_cuts_per_week", "daily_door_openings", "repair_cost_last_12m",
               "shop_monthly_sales_rs"]


def new_coolers(n, prefix):
    df = gd.make_coolers(n).drop(columns="broke_down_next_30d")
    df["cooler_id"] = [f"{prefix}-{i + 1:04d}" for i in range(n)]
    return df[UPLOAD_COLS]


def save(df, name):
    df.to_csv(OUT / name, index=False)
    print(f"{name:<36} {len(df):>5} rows")


def main():
    OUT.mkdir(exist_ok=True)
    pool = new_coolers(6000, "POOL")

    # 1. A small, clean list
    save(new_coolers(10, "SHOP"), "01_good_10_coolers.csv")

    # 2. A big fleet: shows the model handles 1,000 rows at once
    save(new_coolers(1000, "LDH"), "02_big_fleet_1000_coolers.csv")

    # 3. Old, badly kept coolers: expect mostly High / Medium risk
    old = pool[(pool.age_years >= 7) & (pool.days_since_service > 200)].head(40).copy()
    old["cooler_id"] = [f"OLD-{i + 1:03d}" for i in range(len(old))]
    save(old, "03_old_neglected_coolers.csv")

    # 4. New, well-serviced coolers: expect almost all Low risk
    new = pool[(pool.age_years <= 2) & (pool.days_since_service < 90)
               & (pool.repairs_last_12m == 0)].head(40).copy()
    new["cooler_id"] = [f"NEW-{i + 1:03d}" for i in range(len(new))]
    save(new, "04_new_coolers.csv")

    # 5. One area only (Giaspura has the most power cuts)
    gia = pool[pool.area == "Giaspura"].head(60).copy()
    gia["cooler_id"] = [f"GIA-{i + 1:03d}" for i in range(len(gia))]
    save(gia, "05_one_area_giaspura.csv")

    # 6. Typed by hand in Excel: Title Case headers, no ID, only the required columns,
    #    cooler models written in different capitals
    excel = pool.sample(15, random_state=1)[UPLOAD_COLS[3:11]].copy()
    excel["model_type"] = excel["model_type"].map(
        {"Single door 300 L": "single door 300 l", "Double door 400 L": "DOUBLE DOOR 400 L",
         "Mini 110 L": "Mini 110 l"})
    excel.columns = [c.replace("_", " ").title() for c in excel.columns]
    save(excel, "06_excel_style_headers.csv")

    # 7. Messy: blanks, text in number columns, a negative age, an unknown cooler model
    messy = pool.sample(12, random_state=2).copy().astype(object)
    messy["cooler_id"] = [f"MSY-{i + 1:02d}" for i in range(len(messy))]
    messy.iloc[2, messy.columns.get_loc("age_years")] = "five"
    messy.iloc[4, messy.columns.get_loc("days_since_service")] = ""
    messy.iloc[6, messy.columns.get_loc("age_years")] = -3
    messy.iloc[8, messy.columns.get_loc("model_type")] = "Triple door 600 L"
    messy.iloc[10, messy.columns.get_loc("repair_cost_last_12m")] = ""
    save(messy, "07_messy_with_errors.csv")

    # 8. Wrong file: a sales sheet, not a cooler list -> should show "columns missing"
    wrong = pd.DataFrame({"week": pd.date_range("2026-11-02", periods=20, freq="W-MON").date,
                          "product": "Coca-Cola 250 ml", "cases_sold": np.arange(3000, 3200, 10)})
    save(wrong, "08_wrong_file_sales.csv")

    # 9. Only the header line, no coolers -> should say "no rows"
    save(pd.DataFrame(columns=UPLOAD_COLS), "09_empty_file.csv")


def big_files():
    """Large files for stress-testing both uploads."""
    gd.rng = np.random.default_rng(4242)

    # B1. 5,000 coolers across every area (a whole city's fleet)
    save(new_coolers(5000, "CITY")[TEMPLATE_COLS], "10_large_5000_coolers.csv")

    # B2. 10,000 coolers (all of Punjab) - the biggest test
    save(new_coolers(10000, "PB")[TEMPLATE_COLS], "11_huge_10000_coolers.csv")

    # B3. 2,000 coolers with about 2% bad rows mixed in (blanks, text, negatives)
    mix = new_coolers(2000, "MIX")[TEMPLATE_COLS].astype(object)
    r = np.random.default_rng(7)
    bad = r.choice(len(mix), 40, replace=False)
    for k, i in enumerate(bad):
        col, val = [("age_years", "old"), ("days_since_service", ""), ("age_years", -2),
                    ("model_type", "Triple door 600 L")][k % 4]
        mix.iloc[i, mix.columns.get_loc(col)] = val
    save(mix, "12_large_2000_with_some_errors.csv")



def update_file():
    """13: 20 coolers already in the list (serviced since, so their details changed) + 15 new coolers."""
    gd.rng = np.random.default_rng(1313)
    old = pd.read_csv(gd.DATA_DIR / "cooler_fleet.csv")
    old = old.sort_values("days_since_service", ascending=False).head(20).copy()
    old["days_since_service"] = 3              # the service team visited them this week
    old["complaints_last_90d"] = 0
    old["avg_internal_temp_c"] = 4.2
    new = new_coolers(15, "NEW25")
    save(pd.concat([old[TEMPLATE_COLS], new[TEMPLATE_COLS]]), "13_update_20_old_add_15_new.csv")


if __name__ == "__main__":
    main()
    big_files()
    update_file()
