"""
cooler_store.py: the company's main cooler list, kept up to date by uploads.

Files (in data/):
  cooler_fleet.csv   original SAMPLE list of coolers in shops (never changed by the website)
  cooler_list.csv    the main list the website uses (created from cooler_fleet.csv on first run)

Rules when a cooler file is saved to the list:
  * a cooler_id that is NOT in the list   -> added as a NEW cooler
  * a cooler_id that IS already in the list -> its details are UPDATED with the new values
  * coolers that are not in the file      -> kept exactly as they are (nothing is deleted)

"Old" = was in the original list.  "New" = added later by an upload.
"""
import shutil
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from generate_data import AREAS

DATA = Path(__file__).parent / "data"
BASE_LIST = DATA / "cooler_fleet.csv"
LIVE_LIST = DATA / "cooler_list.csv"

ORIGINAL = "Original list"
DETAIL_COLUMNS = ["area", "shop_type", "model_type", "age_years", "repairs_last_12m",
                  "avg_internal_temp_c", "complaints_last_90d", "days_since_service",
                  "area_power_cuts_per_week", "daily_door_openings", "repair_cost_last_12m",
                  "shop_monthly_sales_rs"]


def load_coolers() -> pd.DataFrame:
    """The main cooler list, with columns: status (Old / New), source, added_on, updated_on."""
    if not LIVE_LIST.exists():
        base = pd.read_csv(BASE_LIST)
        base = base.assign(source=ORIGINAL, added_on="", updated_on="")
        base.to_csv(LIVE_LIST, index=False)
    df = pd.read_csv(LIVE_LIST, dtype={"cooler_id": str, "added_on": str, "updated_on": str},
                     keep_default_na=False, na_values=[""])
    for c in ("added_on", "updated_on"):
        df[c] = df[c].fillna("")
    df["status"] = np.where(df["source"] == ORIGINAL, "Old", "New")
    return df


def place_on_map(df: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Coolers without lat / lng get a point near the centre of their area (if the area is known)."""
    df = df.copy()
    for c in ("lat", "lng"):
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    need = df["lat"].isna() | df["lng"].isna()
    rng = np.random.default_rng(seed)
    centre = {a.lower(): (v[0], v[1]) for a, v in AREAS.items()}
    for i in df.index[need]:
        c = centre.get(str(df.at[i, "area"]).strip().lower())
        if c:
            df.at[i, "lat"] = round(c[0] + rng.normal(0, 0.006), 5)
            df.at[i, "lng"] = round(c[1] + rng.normal(0, 0.006), 5)
    return df


def preview_save(clean: pd.DataFrame) -> dict:
    """How many coolers in a checked file are new and how many would update existing ones."""
    ids = clean["cooler_id"].astype(str).str.strip()
    existing = set(load_coolers()["cooler_id"])
    unique = ids.drop_duplicates()
    return {"new": int((~unique.isin(existing)).sum()), "update": int(unique.isin(existing).sum()),
            "repeated_in_file": int(len(ids) - len(unique))}


def save_upload(clean: pd.DataFrame, file_name: str) -> dict:
    """Add new coolers and update existing ones. Nothing is ever deleted."""
    today = str(date.today())
    live = load_coolers().drop(columns="status")
    up = clean.copy()
    up["cooler_id"] = up["cooler_id"].astype(str).str.strip()
    up = up.drop_duplicates("cooler_id", keep="last")       # same ID twice in a file -> last row wins

    is_old = up["cooler_id"].isin(set(live["cooler_id"]))
    upd, new = up[is_old], up[~is_old]

    # ---- update existing coolers with the new values ---------------------
    live = live.set_index("cooler_id")
    for col in DETAIL_COLUMNS:
        if col not in upd.columns:
            continue
        vals = upd.set_index("cooler_id")[col]
        if col in ("area", "shop_type"):
            vals = vals[~vals.astype(str).isin(["—", "", "nan"])]   # keep the old text if the file left it empty
        else:
            vals = vals.dropna()
        live.loc[vals.index, col] = vals
    live.loc[upd["cooler_id"], "updated_on"] = today
    live = live.reset_index()

    # ---- add new coolers --------------------------------------------------
    if len(new):
        new = place_on_map(new, seed=len(live))
        # shop sales missing -> use a typical shop (the middle value of the list)
        new["shop_monthly_sales_rs"] = new["shop_monthly_sales_rs"].fillna(
            float(live["shop_monthly_sales_rs"].median()))
        new = new.assign(source=f"Upload ({file_name})", added_on=today, updated_on="")
        new = new.reindex(columns=live.columns)
        live = pd.concat([live, new], ignore_index=True)

    backup_coolers(f"before saving {file_name}")
    live.to_csv(LIVE_LIST, index=False)
    no_map = int(new[["lat", "lng"]].isna().any(axis=1).sum()) if len(new) else 0
    return {"added": len(new), "updated": len(upd), "total": len(live), "not_on_map": no_map}


def reset_coolers():
    """Go back to the original sample list (a backup of the current list is kept first)."""
    backup_coolers("before reset")
    LIVE_LIST.unlink(missing_ok=True)


# ---- automatic backups ------------------------------------------------------
# Every Save and Reset first copies the current list into data/backups/, so a
# mistake can always be undone. Only the newest KEEP_BACKUPS copies are kept.
BACKUPS = DATA / "backups"
KEEP_BACKUPS = 20


def backup_coolers(reason: str) -> Path | None:
    if not LIVE_LIST.exists():
        return None
    BACKUPS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    safe = "".join("+" if ch == " " else ch for ch in reason if ch.isalnum() or ch in " -_.()")[:60]
    path = BACKUPS / f"cooler_list_{stamp}__{safe}.csv"
    shutil.copy2(LIVE_LIST, path)
    for old in list_backups()[KEEP_BACKUPS:]:
        old["path"].unlink(missing_ok=True)
    return path


def list_backups() -> list[dict]:
    """Newest first: path, when (text), reason, number of coolers."""
    if not BACKUPS.exists():
        return []
    out = []
    for p in sorted(BACKUPS.glob("cooler_list_*.csv"), reverse=True):
        stamp, _, reason = p.stem[len("cooler_list_"):].partition("__")
        try:
            when = datetime.strptime(stamp, "%Y-%m-%d_%H-%M-%S").strftime("%d %b %Y, %I:%M %p")
        except ValueError:
            when = stamp
        try:
            n = sum(1 for _ in open(p, encoding="utf-8")) - 1
        except OSError:
            n = 0
        out.append({"path": p, "when": when, "reason": reason.replace("+", " "), "coolers": n})
    return out


def restore_backup(path: Path):
    """Put a backup back as the main list (the current list is backed up first)."""
    backup_coolers("before restore")
    shutil.copy2(path, LIVE_LIST)
