import argparse
import json
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

# paul tol colors matching geospatial.py and statistical.py
TEAM_BLUE = "#4477aa"
TEAM_ORANGE = "#ee9933"
TEAM_RED = "#cc3311"
TEAM_GRAY = "#888888"


# load saved xgboost model and metadata json from xgb_artifacts folder
def load_xgb_artifacts(artifacts_dir="xgb_artifacts"):
    artifacts_dir = str(artifacts_dir)
    model_path = os.path.join(artifacts_dir, "crash_severity_model.json")
    meta_path = os.path.join(artifacts_dir, "model_metadata.json")

    if not os.path.exists(model_path) or not os.path.exists(meta_path):
        raise FileNotFoundError(
            "Missing XGBoost artifacts in " + artifacts_dir + ". Run train_xgboost.py first."
        )

    # load trained xgboost classifier
    model = XGBClassifier()
    model.load_model(model_path)

    # load feature lists, categories, and precomputed breakdowns
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    return model, metadata


# predict calibrated injury probability for one user-selected crash scenario
def predict_injury_probability(model, metadata, user_inputs):
    # start with default values and apply user overrides
    row = dict(metadata["defaults"])
    row.update(user_inputs)

    # build 1-row dataframe with exact category lists used during training
    data = {}
    cat_features = set(metadata["categorical_features"])
    for col in metadata["all_features"]:
        val = row[col]
        if col in cat_features:
            data[col] = pd.Categorical([str(val)], categories=metadata["categories"][col])
        else:
            data[col] = [float(val)]

    row_df = pd.DataFrame(data)
    raw_prob = float(model.predict_proba(row_df)[0, 1])

    # convert weighted probability back to real-world scale using scale_pos_weight
    weight = float(metadata.get("scale_pos_weight", 1.0))
    raw_prob = min(max(raw_prob, 1e-6), 1.0 - 1e-6)
    calibrated_odds = (raw_prob / (1.0 - raw_prob)) / max(weight, 1e-6)
    calibrated_prob = calibrated_odds / (1.0 + calibrated_odds)
    return float(calibrated_prob)


# draw horizontal bar chart of xgboost gain feature importances
def plot_feature_importance(ax, metadata, top_n=14, selected_feature=None):
    # clear old plot
    ax.clear()

    # take top features and reverse so largest is at the top of barh
    items = metadata["feature_importances"][:top_n]
    items = list(reversed(items))

    labels = []
    scores = []
    colors = []
    for item in items:
        labels.append(item["label"])
        scores.append(item["importance"] * 100.0)
        # highlight the inspected feature in orange and keep others blue
        if item["feature"] == selected_feature:
            colors.append(TEAM_ORANGE)
        else:
            colors.append(TEAM_BLUE)

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, scores, color=colors, edgecolor="none", height=0.72)

    # label axes and title
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Relative Feature Importance (% of Total Gain)")
    ax.set_title(
        f"XGBoost Crash Severity Predictors (ROC-AUC = {metadata['roc_auc']:.3f})",
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    max_score = max(scores) if scores else 1.0
    ax.set_xlim(0, max_score * 1.18)

    # write percentage next to each bar
    for bar, val in zip(bars, scores):
        ax.text(
            val + max_score * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontsize=8,
        )


# draw horizontal bar chart of real injury rates for each category of a feature
def plot_feature_breakdown(ax, metadata, feature_name, top_k=10):
    # clear old plot
    ax.clear()

    entries = metadata["breakdowns"].get(feature_name, [])
    if not entries:
        ax.text(0.5, 0.5, "No breakdown available for " + str(feature_name), ha="center", va="center")
        ax.set_axis_off()
        return

    # limit long categorical lists to top_k most common categories
    if feature_name in metadata["categorical_features"] and len(entries) > top_k:
        entries = entries[:top_k]

    # sort ascending so highest injury rate bar sits at the top
    entries = sorted(entries, key=lambda e: e["injury_pct"])

    labels = []
    rates = []
    counts = []
    colors = []
    baseline = float(metadata["baseline_injury_pct"])

    for e in entries:
        lbl = e["label"].title() if e["label"].isupper() else e["label"]
        # shorten very long category names so y ticks fit cleanly
        if len(lbl) > 26:
            lbl = lbl[:24] + ".."
        labels.append(lbl)
        rates.append(e["injury_pct"])
        counts.append(e["count"])
        if e["injury_pct"] >= baseline:
            colors.append(TEAM_ORANGE)
        else:
            colors.append(TEAM_BLUE)

    y_pos = np.arange(len(labels))
    bars = ax.barh(y_pos, rates, color=colors, height=0.7)

    # draw dashed vertical line for citywide average
    ax.axvline(baseline, color="#333333", linestyle="--", linewidth=1.3, label=f"Citywide Avg ({baseline:.1f}%)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Injury / Fatal Crash Rate (%)")

    feat_label = metadata["feature_labels"].get(feature_name, feature_name)
    ax.set_title(f"Injury Rate by {feat_label}", fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8)

    max_rate = max(max(rates), baseline) if rates else baseline
    ax.set_xlim(0, max_rate * 1.28)

    # label each bar with rate and sample size n
    for bar, rate, cnt in zip(bars, rates, counts):
        ax.text(
            rate + max_rate * 0.015,
            bar.get_y() + bar.get_height() / 2.0,
            f"{rate:.1f}% (n={cnt:,})",
            va="center",
            ha="left",
            fontsize=7.5,
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8),
        )


# draw predicted risk bar vs citywide average baseline
def plot_prediction_gauge(ax, prob, baseline_pct):
    # clear old gauge
    ax.clear()

    pred_pct = prob * 100.0
    categories = ["Citywide Average", "Selected Scenario"]
    values = [baseline_pct, pred_pct]

    # pick bar color and text label based on risk level
    if pred_pct < baseline_pct:
        scenario_color = TEAM_BLUE
        risk_label = "Below Average Risk"
    elif pred_pct < baseline_pct * 1.8:
        scenario_color = TEAM_ORANGE
        risk_label = "Elevated Risk"
    else:
        scenario_color = TEAM_RED
        risk_label = "High Injury Risk"

    bars = ax.barh(categories, values, color=[TEAM_GRAY, scenario_color], height=0.5)
    ax.axvline(baseline_pct, color="#333333", linestyle="--", linewidth=1.1)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Predicted Injury / Fatal Crash Probability (%)")
    ax.set_title(f"Scenario Risk Estimate: {pred_pct:.1f}% ({risk_label})", fontweight="bold", fontsize=9.5)
    ax.grid(axis="x", linestyle="--", alpha=0.35)

    # put exact percentage next to both bars
    for bar, val in zip(bars, values):
        ax.text(
            min(val + 1.5, 88),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.1f}%",
            va="center",
            ha="left",
            fontweight="bold",
            fontsize=9,
        )


def main():
    # parse command line arguments
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts-dir", default="xgb_artifacts")
    parser.add_argument("--feature", default="first_crash_type")
    parser.add_argument("--save", default=None)
    args = parser.parse_args()

    # load model and draw feature importance + breakdown preview
    model, metadata = load_xgb_artifacts(args.artifacts_dir)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    plot_feature_importance(ax1, metadata, selected_feature=args.feature)
    plot_feature_breakdown(ax2, metadata, args.feature)
    fig.tight_layout()

    # test one sample prediction in terminal
    sample_prob = predict_injury_probability(
        model,
        metadata,
        {
            "first_crash_type": "ANGLE",
            "intersection_related": "Y",
            "lighting_condition": "DARKNESS, LIGHTED ROAD",
            "hour": 2,
        },
    )
    print(f"Sample high-risk scenario probability: {sample_prob * 100:.2f}%")

    if args.save:
        fig.savefig(args.save, dpi=150)
        print("Saved preview chart to", args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()
