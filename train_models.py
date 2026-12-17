"""
train_models.py — trains, tests and saves BevSight's ML model.

Cooler breakdown   (classification: will it break in the next 30 days? yes/no)

We train a simple baseline (Logistic Regression) and a Random Forest, test both
on coolers they have never seen, and keep the better one.

Run:  python train_models.py      (after python generate_data.py)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
DATA, MODELS = ROOT / "data", ROOT / "models"
SEED = 42
# Flag a cooler as "will break" when its chance is 30% or more: missing a
# breakdown (lost summer sales) costs more than one extra check-up.
THRESHOLD = 0.30

# ===========================================================================
# MODEL 1 — Cooler breakdown prediction
# ===========================================================================
COOLER_NUMERIC = [
    "age_years", "repairs_last_12m", "avg_internal_temp_c", "complaints_last_90d",
    "days_since_service", "area_power_cuts_per_week", "daily_door_openings",
]
COOLER_CATEGORICAL = ["model_type"]
COOLER_FEATURES = COOLER_NUMERIC + COOLER_CATEGORICAL
COOLER_TARGET = "broke_down_next_30d"

FEATURE_LABELS = {
    "age_years": "Age (years)",
    "repairs_last_12m": "Repairs in last 12 months",
    "avg_internal_temp_c": "Inside temperature (°C)",
    "complaints_last_90d": "Complaints in last 90 days",
    "days_since_service": "Days since last service",
    "area_power_cuts_per_week": "Power cuts per week (area)",
    "daily_door_openings": "Door openings per day",
    "model_type": "Cooler model",
}


def cooler_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), COOLER_NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), COOLER_CATEGORICAL),
    ])


def classification_metrics(y_true, prob, threshold=THRESHOLD):
    pred = (prob >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "roc_auc": roc_auc_score(y_true, prob),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),  # [[TN, FP], [FN, TP]]
    }


def train_cooler_model():
    df = pd.read_csv(DATA / "cooler_history.csv")
    X, y = df[COOLER_FEATURES], df[COOLER_TARGET]
    # stratify keeps the same share of breakdowns in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, max_depth=8, min_samples_leaf=5,
            random_state=SEED, n_jobs=-1),
    }
    results, fitted = {}, {}
    for name, model in candidates.items():
        pipe = Pipeline([("prep", cooler_preprocessor()), ("model", model)])
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        results[name] = classification_metrics(y_test, prob)
        fitted[name] = pipe

    best = max(results, key=lambda n: results[n]["roc_auc"])
    best_pipe = fitted[best]

    # Which inputs matter most? Shuffle one column at a time and see how much
    # the model gets worse (permutation importance — works for any model).
    imp = permutation_importance(best_pipe, X_test, y_test, scoring="roc_auc",
                                 n_repeats=10, random_state=SEED, n_jobs=-1)
    importance = sorted(
        ({"feature": FEATURE_LABELS[f], "importance": float(v)}
         for f, v in zip(COOLER_FEATURES, imp.importances_mean)),
        key=lambda d: d["importance"], reverse=True)

    # Retrain the winner on ALL history before using it on today's fleet
    final = Pipeline([("prep", cooler_preprocessor()), ("model", candidates[best])])
    final.fit(X, y)
    joblib.dump({"pipeline": final, "features": COOLER_FEATURES, "name": best},
                MODELS / "cooler_model.joblib")

    return {
        "best": best,
        "results": results,
        "importance": importance,
        "n_train": len(X_train), "n_test": len(X_test),
        "breakdown_rate": float(y.mean()),
        "threshold": THRESHOLD,
    }


def show(title, info, keys):
    print(f"\n=== {title} ===")
    for name, m in info["results"].items():
        mark = "  <-- chosen" if name == info["best"] else ""
        print(f"{name:20s} " + "  ".join(
            f"{k}={m[k]:.1%}" if k in ("accuracy", "precision", "recall", "f1") else f"{k}={m[k]:.3f}"
            for k in keys) + mark)
    print("Top factors: " + ", ".join(d["feature"] for d in info["importance"][:4]))


if __name__ == "__main__":
    MODELS.mkdir(exist_ok=True)
    cooler = train_cooler_model()
    (MODELS / "metrics.json").write_text(json.dumps({"cooler": cooler}, indent=2, default=float))
    show("Cooler breakdown (test set: %d coolers)" % cooler["n_test"], cooler,
         ["accuracy", "precision", "recall", "f1", "roc_auc"])
    print("\nSaved models/cooler_model.joblib, models/metrics.json")
