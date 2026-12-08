import argparse
import json
import os
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# columns to load from the shared cleaned crashes file
# skipping injury counts and crash_type to avoid target leakage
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

# numeric and categorical feature lists for xgboost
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

# readable labels for the plots and dropdowns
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


# load cleaned crash data and build features + binary severity target
def load_and_prepare_data(cleaned_csv_path):
    cleaned_csv_path = str(cleaned_csv_path)
    # make sure the cleaned dataset exists before reading
    if not os.path.exists(cleaned_csv_path):
        raise FileNotFoundError(
            cleaned_csv_path + " not found. Run preprocessing.py first."
        )

    # read only the needed columns from disk
    print("Loading shared cleaned data from", cleaned_csv_path, "...")
    df = pd.read_csv(cleaned_csv_path, usecols=CLEANED_COLUMNS, low_memory=False)

    # keep only crashes where severity is known
    valid_levels = ["Non-injury", "Injury", "Fatal"]
    df = df[df["severity"].isin(valid_levels)].copy()

    # target = 1 if injury or fatal, 0 if non-injury
    df["is_injury"] = df["severity"].isin(["Injury", "Fatal"]).astype(int)

    # convert speed limit to numbers and treat 0 or negative as missing like statistical.py
    df["posted_speed_limit"] = pd.to_numeric(df["posted_speed_limit"], errors="coerce")
    df.loc[df["posted_speed_limit"] <= 0, "posted_speed_limit"] = np.nan
    df["posted_speed_limit"] = df["posted_speed_limit"].clip(upper=75)

    # clean vehicle count and time fields
    df["num_units"] = pd.to_numeric(df["num_units"], errors="coerce").fillna(2).clip(1, 10)
    df["hour"] = pd.to_numeric(df["hour"], errors="coerce").fillna(12).astype(int)
    df["day_of_week"] = pd.to_numeric(df["day_of_week"], errors="coerce").fillna(5).astype(int)
    df["month"] = pd.to_numeric(df["month"], errors="coerce").fillna(7).astype(int)

    # fill missing Y/N flags with N
    df["intersection_related"] = (
        df["intersection_related_i"].fillna("N").astype(str).str.strip().str.upper()
    )
    df["work_zone"] = (
        df["work_zone_i"].fillna("N").astype(str).str.strip().str.upper()
    )

    # standardize remaining categorical columns
    for col in CATEGORICAL_FEATURES:
        if col != "intersection_related" and col != "work_zone":
            vals = df[col].fillna("UNKNOWN").astype(str).str.strip().str.upper()
            df[col] = vals.replace("", "UNKNOWN")

    print(f"Prepared {len(df):,} crash records with known severity.")
    print(f"Injury/Fatal rate: {100.0 * df['is_injury'].mean():.2f}%")
    return df


# calculate injury rate and count for every category or bin of each feature
def compute_feature_breakdowns(df):
    breakdowns = {}

    # compute breakdown for each categorical column
    for col in CATEGORICAL_FEATURES:
        grouped = (
            df.groupby(col, observed=False)["is_injury"]
            .agg(count="size", injury_rate="mean")
            .reset_index()
        )
        # convert injury rate to percentage and sort by count descending
        grouped["injury_pct"] = (grouped["injury_rate"] * 100.0).round(2)
        grouped = grouped.sort_values("count", ascending=False)

        rows_list = []
        for i in range(len(grouped)):
            row = grouped.iloc[i]
            rows_list.append({
                "label": str(row[col]),
                "count": int(row["count"]),
                "injury_pct": float(row["injury_pct"]),
            })
        breakdowns[col] = rows_list

    # bin speed limit into readable mph ranges (ignoring missing values)
    df_speed = df.dropna(subset=["posted_speed_limit"])[["posted_speed_limit", "is_injury"]].copy()
    df_speed["speed_bin"] = pd.cut(
        df_speed["posted_speed_limit"],
        bins=[0, 20, 30, 40, 50, 100],
        labels=["1-20 mph", "25-30 mph", "35-40 mph", "45-50 mph", "55+ mph"],
    )
    g_speed = df_speed.groupby("speed_bin", observed=False)["is_injury"].agg(
        count="size", injury_rate="mean"
    )
    speed_list = []
    for idx, row in g_speed.iterrows():
        if row["count"] > 0:
            speed_list.append({
                "label": str(idx),
                "count": int(row["count"]),
                "injury_pct": round(float(row["injury_rate"] * 100.0), 2),
            })
    breakdowns["posted_speed_limit"] = speed_list

    # group num_units into 1, 2, 3, or 4+ units
    df_tmp = df[["is_injury"]].copy()
    unit_labels = []
    for v in df["num_units"]:
        if v >= 4:
            unit_labels.append("4+ units")
        else:
            unit_labels.append(f"{int(v)} unit(s)")
    df_tmp["unit_bin"] = unit_labels
    g_units = df_tmp.groupby("unit_bin", observed=False)["is_injury"].agg(
        count="size", injury_rate="mean"
    )
    unit_list = []
    for idx, row in g_units.iterrows():
        unit_list.append({
            "label": str(idx),
            "count": int(row["count"]),
            "injury_pct": round(float(row["injury_rate"] * 100.0), 2),
        })
    breakdowns["num_units"] = unit_list

    # group hours into 4 time-of-day windows
    df_tmp["hour_bin"] = pd.cut(
        df["hour"],
        bins=[-1, 5, 11, 17, 23],
        labels=["Late Night (0-5)", "Morning (6-11)", "Afternoon (12-17)", "Evening (18-23)"],
    )
    g_hour = df_tmp.groupby("hour_bin", observed=False)["is_injury"].agg(
        count="size", injury_rate="mean"
    )
    hour_list = []
    for idx, row in g_hour.iterrows():
        hour_list.append({
            "label": str(idx),
            "count": int(row["count"]),
            "injury_pct": round(float(row["injury_rate"] * 100.0), 2),
        })
    breakdowns["hour"] = hour_list

    # compute injury rate by day of week (1=Mon .. 7=Sun)
    day_names = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}
    g_dow = df.groupby("day_of_week")["is_injury"].agg(count="size", injury_rate="mean")
    dow_list = []
    for idx, row in g_dow.iterrows():
        dow_list.append({
            "label": day_names[int(idx)],
            "count": int(row["count"]),
            "injury_pct": round(float(row["injury_rate"] * 100.0), 2),
        })
    breakdowns["day_of_week"] = dow_list

    # compute injury rate by month (1=Jan .. 12=Dec)
    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }
    g_month = df.groupby("month")["is_injury"].agg(count="size", injury_rate="mean")
    month_list = []
    for idx, row in g_month.iterrows():
        month_list.append({
            "label": month_names[int(idx)],
            "count": int(row["count"]),
            "injury_pct": round(float(row["injury_rate"] * 100.0), 2),
        })
    breakdowns["month"] = month_list

    return breakdowns


# train xgboost classifier, evaluate metrics, and save model + metadata to disk
def train_and_save(cleaned_csv_path, output_dir):
    df = load_and_prepare_data(cleaned_csv_path)

    # save sorted category lists so single-row prediction uses the same codes
    category_lists = {}
    X = df[ALL_FEATURES].copy()
    for col in CATEGORICAL_FEATURES:
        cats = sorted(X[col].astype(str).unique().tolist())
        category_lists[col] = cats
        X[col] = pd.Categorical(X[col].astype(str), categories=cats)

    y = df["is_injury"].values

    # split 80% train and 20% test keeping the same injury ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # compute class weight because non-injury crashes are much more common
    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / pos_count

    # create and fit the xgboost classifier using gain importance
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

    # evaluate model predictions on the 20% test set
    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    roc_auc = float(roc_auc_score(y_test, probs))
    accuracy = float(accuracy_score(y_test, preds))
    cm = confusion_matrix(y_test, preds).tolist()

    print(f"\nTest ROC-AUC : {roc_auc:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    print("Confusion Matrix [[TN, FP], [FN, TP]]:", cm)
    print(classification_report(y_test, preds, target_names=["Non-injury", "Injury/Fatal"]))

    # collect and sort feature importances from highest to lowest
    importances = []
    for feat, score in zip(ALL_FEATURES, model.feature_importances_):
        importances.append({
            "feature": feat,
            "label": FEATURE_LABELS[feat],
            "importance": float(score),
        })
    importances.sort(key=lambda item: item["importance"], reverse=True)

    # pick default values (most common category / median number) for the dashboard
    defaults = {}
    for col in CATEGORICAL_FEATURES:
        defaults[col] = str(df[col].mode().iloc[0])
    defaults["posted_speed_limit"] = int(df["posted_speed_limit"].dropna().median())
    defaults["num_units"] = int(df["num_units"].median())
    defaults["hour"] = 16
    defaults["day_of_week"] = 5
    defaults["month"] = 7

    # pack all stats and breakdowns into a metadata dictionary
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

    # create output folder and save model + metadata json
    output_dir = str(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, "crash_severity_model.json")
    meta_path = os.path.join(output_dir, "model_metadata.json")

    model.save_model(model_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Saved model to", os.path.abspath(model_path))
    print("Saved metadata to", os.path.abspath(meta_path))


def main():
    # set up command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input", default="cleaned_crashes/crashes_cleaned.csv")
    parser.add_argument("-o", "--output-dir", default="xgb_artifacts")
    args = parser.parse_args()

    # run training and save outputs
    train_and_save(args.input, args.output_dir)


if __name__ == "__main__":
    main()
