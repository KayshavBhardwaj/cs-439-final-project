"""Train an XGBoost classifier to predict Chicago traffic crash injury severity.

Reads the shared cleaned dataset produced by `preprocessing.py`
(`cleaned_crashes/crashes_cleaned.csv`), trains an XGBoost binary classifier
to predict whether a crash results in Injury or Fatal severity vs. Non-injury,
and saves the model plus summary metadata for `xgboost_charts.py` and
`kayshav_dashboard.py`.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


# Columns read from preprocessing.py's cleaned_crashes/crashes_cleaned.csv.
# Post-crash injury counts and crash_type are excluded to avoid leakage.
CLEANED_COLUMNS = [
    "severity",
    "posted_speed_limit",
    "num_units",
    "hour",
    "day_of_week",
    "month",
    "first_crash_type",
    "intersection_related_i",
    "trafficway_type",
    "roadway_surface_cond",
    "lighting_condition",
    "weather_condition",
    "traffic_control_device",
    "road_defect",
    "work_zone_i",
]

NUMERIC_FEATURES = [
    "posted_speed_limit",
    "num_units",
    "hour",
    "day_of_week",
    "month",
]

CATEGORICAL_FEATURES = [
    "first_crash_type",
    "intersection_related",
    "trafficway_type",
    "roadway_surface_cond",
    "lighting_condition",
    "weather_condition",
    "traffic_control_device",
    "road_defect",
    "work_zone",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_LABELS = {
    "first_crash_type": "First Crash Type",
    "intersection_related": "Intersection Related",
    "num_units": "Vehicles Involved (Num Units)",
    "trafficway_type": "Trafficway Type",
    "roadway_surface_cond": "Roadway Surface",
    "posted_speed_limit": "Posted Speed Limit (mph)",
    "lighting_condition": "Lighting Condition",
    "weather_condition": "Weather Condition",
    "hour": "Hour of Day",
    "traffic_control_device": "Traffic Control Device",
    "road_defect": "Road Defect",
    "month": "Month",
    "day_of_week": "Day of Week",
    "work_zone": "Work Zone",
}


def load_and_prepare_data(cleaned_csv_path):
    """Load shared cleaned crash records and prepare model features & target."""
    cleaned_csv_path = Path(cleaned_csv_path)
    if not cleaned_csv_path.exists():
        raise FileNotFoundError(
            f"{cleaned_csv_path} not found. Run `python preprocessing.py <raw_csv>` first."
        )

    print(f"Loading shared cleaned data from {cleaned_csv_path} ...")
    df = pd.read_csv(cleaned_csv_path, usecols=CLEANED_COLUMNS, low_memory=False)

    # Keep only rows with known severity (matching statistical.py / geospatial.py)
    df = df[df["severity"].isin(["Non-injury", "Injury", "Fatal"])].copy()
    df["is_injury"] = df["severity"].isin(["Injury", "Fatal"]).astype(int)

    # Match statistical.py: treat posted_speed_limit <= 0 as missing placeholder
    df["posted_speed_limit"] = pd.to_numeric(df["posted_speed_limit"], errors="coerce")
    df.loc[df["posted_speed_limit"] <= 0, "posted_speed_limit"] = np.nan
    df["posted_speed_limit"] = df["posted_speed_limit"].clip(upper=75)

    df["num_units"] = pd.to_numeric(df["num_units"], errors="coerce").fillna(2).clip(1, 10)
    df["hour"] = pd.to_numeric(df["hour"], errors="coerce").fillna(12).astype(int)
    df["day_of_week"] = pd.to_numeric(df["day_of_week"], errors="coerce").fillna(5).astype(int)
    df["month"] = pd.to_numeric(df["month"], errors="coerce").fillna(7).astype(int)

    # Rename Y/N flag columns cleanly and fill missing flags with "N"
    df["intersection_related"] = (
        df["intersection_related_i"].fillna("N").astype(str).str.strip().str.upper()
    )
    df["work_zone"] = (
        df["work_zone_i"].fillna("N").astype(str).str.strip().str.upper()
    )

    for col in CATEGORICAL_FEATURES:
        if col not in ("intersection_related", "work_zone"):
            df[col] = (
                df[col].fillna("UNKNOWN").astype(str).str.strip().str.upper().replace("", "UNKNOWN")
            )

    print(f"Prepared {len(df):,} crash records with known severity.")
    print(f"Injury/Fatal rate: {100.0 * df['is_injury'].mean():.2f}%")
    return df


def compute_feature_breakdowns(df):
    """Compute empirical injury rates across categories/bins for each feature."""
    breakdowns = {}

    for col in CATEGORICAL_FEATURES:
        grouped = (
            df.groupby(col, observed=False)["is_injury"]
            .agg(count="size", injury_rate="mean")
            .reset_index()
        )
        grouped["injury_pct"] = (grouped["injury_rate"] * 100.0).round(2)
        grouped = grouped.sort_values("count", ascending=False)
        breakdowns[col] = [
            {
                "label": str(row[col]),
                "count": int(row["count"]),
                "injury_pct": float(row["injury_pct"]),
            }
            for _, row in grouped.iterrows()
        ]

    # Exclude NaN (including <= 0 placeholders) from speed limit breakdown, matching statistical.py
    df_speed = df.dropna(subset=["posted_speed_limit"])[["posted_speed_limit", "is_injury"]].copy()
    df_speed["speed_bin"] = pd.cut(
        df_speed["posted_speed_limit"],
        bins=[0, 20, 30, 40, 50, 100],
        labels=["1-20 mph", "25-30 mph", "35-40 mph", "45-50 mph", "55+ mph"],
    )
    g_speed = df_speed.groupby("speed_bin", observed=False)["is_injury"].agg(
        count="size", injury_rate="mean"
    )
    breakdowns["posted_speed_limit"] = [
        {
            "label": str(idx),
            "count": int(row["count"]),
            "injury_pct": round(float(row["injury_rate"] * 100.0), 2),
        }
        for idx, row in g_speed.iterrows()
        if row["count"] > 0
    ]

    df_tmp = df[["is_injury"]].copy()
    df_tmp["unit_bin"] = df["num_units"].apply(
        lambda v: "4+ units" if v >= 4 else f"{int(v)} unit(s)"
    )
    g_units = df_tmp.groupby("unit_bin", observed=False)["is_injury"].agg(
        count="size", injury_rate="mean"
    )
    breakdowns["num_units"] = [
        {
            "label": str(idx),
            "count": int(row["count"]),
            "injury_pct": round(float(row["injury_rate"] * 100.0), 2),
        }
        for idx, row in g_units.iterrows()
    ]

    df_tmp["hour_bin"] = pd.cut(
        df["hour"],
        bins=[-1, 5, 11, 17, 23],
        labels=["Late Night (0-5)", "Morning (6-11)", "Afternoon (12-17)", "Evening (18-23)"],
    )
    g_hour = df_tmp.groupby("hour_bin", observed=False)["is_injury"].agg(
        count="size", injury_rate="mean"
    )
    breakdowns["hour"] = [
        {
            "label": str(idx),
            "count": int(row["count"]),
            "injury_pct": round(float(row["injury_rate"] * 100.0), 2),
        }
        for idx, row in g_hour.iterrows()
    ]

    day_names = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}
    g_dow = df.groupby("day_of_week")["is_injury"].agg(count="size", injury_rate="mean")
    breakdowns["day_of_week"] = [
        {
            "label": day_names[int(idx)],
            "count": int(row["count"]),
            "injury_pct": round(float(row["injury_rate"] * 100.0), 2),
        }
        for idx, row in g_dow.iterrows()
    ]

    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }
    g_month = df.groupby("month")["is_injury"].agg(count="size", injury_rate="mean")
    breakdowns["month"] = [
        {
            "label": month_names[int(idx)],
            "count": int(row["count"]),
            "injury_pct": round(float(row["injury_rate"] * 100.0), 2),
        }
        for idx, row in g_month.iterrows()
    ]

    return breakdowns


def train_and_save(cleaned_csv_path, output_dir):
    """Train XGBClassifier, evaluate on held-out test set, and save artifacts."""
    df = load_and_prepare_data(cleaned_csv_path)

    category_lists = {}
    X = df[ALL_FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        cats = sorted(X[col].astype(str).unique().tolist())
        category_lists[col] = cats
        X[col] = pd.Categorical(X[col].astype(str), categories=cats)

    y = df["is_injury"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count

    print("Training XGBoost classifier...")
    model = XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        enable_categorical=True,
        importance_type="gain",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    roc_auc = float(roc_auc_score(y_test, probs))
    accuracy = float(accuracy_score(y_test, preds))
    cm = confusion_matrix(y_test, preds).tolist()

    print(f"\nTest ROC-AUC : {roc_auc:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    print("Confusion Matrix [[TN, FP], [FN, TP]]:", cm)
    print(classification_report(y_test, preds, target_names=["Non-injury", "Injury/Fatal"]))

    importances = [
        {
            "feature": feat,
            "label": FEATURE_LABELS[feat],
            "importance": float(score),
        }
        for feat, score in zip(ALL_FEATURES, model.feature_importances_)
    ]
    importances.sort(key=lambda item: item["importance"], reverse=True)

    defaults = {}
    for col in CATEGORICAL_FEATURES:
        defaults[col] = str(df[col].mode().iloc[0])
    defaults["posted_speed_limit"] = int(df["posted_speed_limit"].dropna().median())
    defaults["num_units"] = int(df["num_units"].median())
    defaults["hour"] = 16
    defaults["day_of_week"] = 5
    defaults["month"] = 7

    metadata = {
        "n_records": int(len(df)),
        "baseline_injury_pct": round(float(df["is_injury"].mean() * 100.0), 2),
        "roc_auc": round(roc_auc, 4),
        "accuracy": round(accuracy, 4),
        "scale_pos_weight": round(float(scale_pos_weight), 4),
        "confusion_matrix": cm,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "all_features": ALL_FEATURES,
        "feature_labels": FEATURE_LABELS,
        "categories": category_lists,
        "defaults": defaults,
        "feature_importances": importances,
        "breakdowns": compute_feature_breakdowns(df),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "crash_severity_model.json"
    meta_path = output_dir / "model_metadata.json"

    model.save_model(model_path)
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved model to {model_path.resolve()}")
    print(f"Saved metadata to {meta_path.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Train XGBoost crash severity model.")
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path("cleaned_crashes/crashes_cleaned.csv"),
        help="Path to shared crashes_cleaned.csv from preprocessing.py",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=Path("xgb_artifacts"),
        help="Directory for saved model and metadata",
    )
    args = parser.parse_args()

    train_and_save(args.input, args.output_dir)


if __name__ == "__main__":
    main()
