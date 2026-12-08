import argparse
import os
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

# axis tick labels and team blue color
DAY_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MONTH_LABELS = [
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
]
TEAM_BLUE = "#4477aa"


# find folder containing monthly_counts.csv and hourly_counts.csv
def resolve_summary_dir(data_dir=None):
    # if a folder was passed in, check that one directly
    if data_dir is not None:
        candidate = str(data_dir)
        m_ok = os.path.exists(os.path.join(candidate, "monthly_counts.csv"))
        h_ok = os.path.exists(os.path.join(candidate, "hourly_counts.csv"))
        if m_ok and h_ok:
            return candidate
        raise FileNotFoundError("Missing monthly_counts.csv or hourly_counts.csv in " + candidate)

    # otherwise check repo root first, then cleaned_crashes folder
    for candidate in [".", "cleaned_crashes"]:
        m_ok = os.path.exists(os.path.join(candidate, "monthly_counts.csv"))
        h_ok = os.path.exists(os.path.join(candidate, "hourly_counts.csv"))
        if m_ok and h_ok:
            return candidate

    raise FileNotFoundError("Missing monthly_counts.csv or hourly_counts.csv in . or cleaned_crashes")


# load both summary csv files into dataframes
def load_temporal_data(data_dir=None):
    summary_dir = resolve_summary_dir(data_dir)
    monthly_df = pd.read_csv(os.path.join(summary_dir, "monthly_counts.csv"))
    hourly_df = pd.read_csv(os.path.join(summary_dir, "hourly_counts.csv"))
    return monthly_df, hourly_df


# build sorted list of weather choices for dropdown
def get_weather_options(monthly_df):
    weathers = sorted(monthly_df["weather_condition"].dropna().unique().tolist())
    return ["ALL"] + weathers


# build sorted list of years in the dataset
def get_year_options(monthly_df):
    raw_years = monthly_df["year"].dropna().unique()
    years = []
    for y in raw_years:
        years.append(int(y))
    years.sort()
    return years


# filter dataframe by year range and weather condition
def filter_temporal_frame(df, year_start=None, year_end=None, weather="ALL"):
    filtered = df
    # filter starting year
    if year_start is not None:
        filtered = filtered[filtered["year"] >= int(year_start)]
    # filter ending year
    if year_end is not None:
        filtered = filtered[filtered["year"] <= int(year_end)]
    # filter weather if not ALL
    if weather and weather != "ALL":
        filtered = filtered[filtered["weather_condition"] == weather]
    return filtered


# compute total crashes and injury crash percentage per group
def aggregate_counts_and_rates(df, group_cols):
    # return empty table if no rows match
    if df.empty:
        return pd.DataFrame(columns=group_cols + ["total_crashes", "injury_crashes", "injury_rate"])

    # sum total crashes including unknown severity
    totals = df.groupby(group_cols, as_index=False)["crash_count"].sum()
    totals = totals.rename(columns={"crash_count": "total_crashes"})

    # exclude UNKNOWN severity when calculating injury percentage
    known = df[df["most_severe_injury"] != "UNKNOWN"].copy()
    if known.empty:
        totals["injury_crashes"] = 0
        totals["known_crashes"] = 0
        totals["injury_rate"] = 0.0
        return totals

    # mark any crash that was not NO INDICATION OF INJURY as an injury crash
    known["is_injury"] = known["most_severe_injury"] != "NO INDICATION OF INJURY"

    # count known crashes per group
    known_tot = known.groupby(group_cols, as_index=False)["crash_count"].sum()
    known_tot = known_tot.rename(columns={"crash_count": "known_crashes"})

    # count injury crashes per group
    inj_tot = known[known["is_injury"]].groupby(group_cols, as_index=False)["crash_count"].sum()
    inj_tot = inj_tot.rename(columns={"crash_count": "injury_crashes"})

    # merge totals and calculate rate (%)
    merged = totals.merge(known_tot, on=group_cols, how="left")
    merged = merged.merge(inj_tot, on=group_cols, how="left")
    merged["known_crashes"] = merged["known_crashes"].fillna(0)
    merged["injury_crashes"] = merged["injury_crashes"].fillna(0)
    merged["injury_rate"] = np.where(
        merged["known_crashes"] > 0,
        100.0 * merged["injury_crashes"] / merged["known_crashes"],
        0.0,
    )
    return merged


# draw temporal line chart on ax and return points for hover tooltips
def plot_temporal_trends(
    ax,
    monthly_df,
    view_mode="Yearly",
    metric="Total Crashes",
    year_start=2018,
    year_end=2026,
    weather="ALL",
):
    # clear old plot
    ax.clear()

    # filter data to current selections
    df_filt = filter_temporal_frame(monthly_df, year_start=year_start, year_end=year_end, weather=weather)

    # show message if nothing matched
    if df_filt.empty:
        ax.text(0.5, 0.5, "No crashes match current filters", ha="center", va="center")
        ax.set_axis_off()
        return []

    # check whether plotting crash counts or injury percentage
    is_rate = (metric == "Injury Rate (%)")
    if is_rate:
        y_col = "injury_rate"
        y_label = "Injury / Fatal Crash Rate (%)"
    else:
        y_col = "total_crashes"
        y_label = "Number of Crashes"

    weather_tag = "All Weather" if weather == "ALL" else weather.title()
    hover_points = []

    if view_mode == "Yearly":
        # aggregate by year and sort
        summary = aggregate_counts_and_rates(df_filt, ["year"]).sort_values("year")
        x = summary["year"].to_numpy()
        y = summary[y_col].to_numpy()

        # plot yearly line with circle markers
        ax.plot(x, y, marker="o", linewidth=2.2, markersize=6, color=TEAM_BLUE)
        ax.set_xticks(x)
        ax.set_xlabel("Year (2026 partial)")
        ax.set_ylabel(y_label)
        ax.set_title(f"Yearly {metric} ({year_start}-{year_end}, {weather_tag})", fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)

        # keep y axis starting at 0
        if not is_rate:
            ax.set_ylim(bottom=0, top=max(y.max() * 1.12, 1))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
        else:
            ax.set_ylim(bottom=0, top=max(y.max() * 1.2, 5))

        # store coordinates and tooltip text for each point
        for i in range(len(summary)):
            row = summary.iloc[i]
            yr = int(row["year"])
            val = float(row[y_col])
            cnt = int(row["total_crashes"])
            rate = float(row["injury_rate"])
            label = f"{yr}\nCrashes: {cnt:,}\nInjury Rate: {rate:.2f}%"
            hover_points.append((float(yr), val, label))

    elif view_mode == "Monthly Timeline":
        # aggregate by year and month in chronological order
        summary = aggregate_counts_and_rates(df_filt, ["year", "month"]).sort_values(["year", "month"])
        x = np.arange(len(summary))
        y = summary[y_col].to_numpy()

        # plot full monthly timeline
        ax.plot(x, y, marker="o", linewidth=1.6, markersize=3.5, color=TEAM_BLUE)

        # put x ticks at January of each year
        tick_idx = []
        tick_lbl = []
        for idx in range(len(summary)):
            row = summary.iloc[idx]
            if int(row["month"]) == 1:
                tick_idx.append(idx)
                tick_lbl.append(str(int(row["year"])))
        if len(tick_idx) == 0 and len(summary) > 0:
            tick_idx = [0]
            r0 = summary.iloc[0]
            tick_lbl = [f"{int(r0['year'])}-{int(r0['month']):02d}"]

        ax.set_xticks(tick_idx)
        ax.set_xticklabels(tick_lbl)
        ax.set_xlabel("Timeline (Year-Month)")
        ax.set_ylabel(y_label)
        ax.set_title(f"Monthly {metric} ({year_start}-{year_end}, {weather_tag})", fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_ylim(bottom=0, top=max(y.max() * 1.15, 1))
        if not is_rate:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))

        # save hover points for every month
        for idx in range(len(summary)):
            row = summary.iloc[idx]
            yr = int(row["year"])
            mo = int(row["month"])
            val = float(row[y_col])
            cnt = int(row["total_crashes"])
            rate = float(row["injury_rate"])
            label = f"{MONTH_LABELS[mo - 1]} {yr}\nCrashes: {cnt:,}\nInjury Rate: {rate:.2f}%"
            hover_points.append((float(idx), val, label))

    else:
        # seasonal view: plot one line per year across months 1..12
        summary = aggregate_counts_and_rates(df_filt, ["year", "month"]).sort_values(["year", "month"])
        years = sorted(summary["year"].unique())
        cmap = plt.get_cmap("tab10")
        max_y = 1.0

        # loop through each year and draw its monthly curve
        for idx, yr in enumerate(years):
            sub = summary[summary["year"] == yr].sort_values("month")
            mx = sub["month"].to_numpy()
            my = sub[y_col].to_numpy()
            if len(my) > 0:
                max_y = max(max_y, float(my.max()))

            ax.plot(
                mx,
                my,
                marker="o",
                linewidth=1.7,
                markersize=4,
                color=cmap(idx % 10),
                label=str(int(yr)),
            )

            # save hover points for this year's line
            for j in range(len(sub)):
                row = sub.iloc[j]
                mo = int(row["month"])
                val = float(row[y_col])
                cnt = int(row["total_crashes"])
                rate = float(row["injury_rate"])
                label = f"{MONTH_LABELS[mo - 1]} {int(yr)}\nCrashes: {cnt:,}\nInjury Rate: {rate:.2f}%"
                hover_points.append((float(mo), val, label))

        ax.set_xticks(np.arange(1, 13))
        ax.set_xticklabels(MONTH_LABELS)
        ax.set_xlabel("Month of Year")
        ax.set_ylabel(y_label)
        ax.set_title(f"Seasonal {metric} by Month ({year_start}-{year_end}, {weather_tag})", fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.set_ylim(bottom=0, top=max_y * 1.15)
        if not is_rate:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}"))
        ax.legend(title="Year", fontsize=7.5, ncol=3, loc="lower right")

    return hover_points


# build 7x24 matrices for crash counts and injury rates (day of week x hour)
def compute_heatmap_matrices(hourly_df, year="ALL", weather="ALL"):
    # filter by single year if selected
    if year != "ALL":
        df_filt = filter_temporal_frame(hourly_df, year_start=int(year), year_end=int(year), weather=weather)
    else:
        df_filt = filter_temporal_frame(hourly_df, weather=weather)

    counts = np.zeros((7, 24), dtype=float)
    rates = np.zeros((7, 24), dtype=float)

    if df_filt.empty:
        return counts, rates

    # group by day and hour and fill the 2d arrays
    summary = aggregate_counts_and_rates(df_filt, ["day_of_week", "hour"])
    for i in range(len(summary)):
        row = summary.iloc[i]
        dow_idx = int(row["day_of_week"]) - 1  # convert 1..7 to 0..6
        hr_idx = int(row["hour"])              # 0..23
        if 0 <= dow_idx < 7 and 0 <= hr_idx < 24:
            counts[dow_idx, hr_idx] = float(row["total_crashes"])
            rates[dow_idx, hr_idx] = float(row["injury_rate"])

    return counts, rates


# find maximum value across all single years so colorbar scale stays fixed
def compute_max_yearly_heatmap_scale(hourly_df, metric="Total Crashes", weather="ALL"):
    years = sorted(hourly_df["year"].dropna().unique())
    global_max = 1.0
    for yr in years:
        counts, rates = compute_heatmap_matrices(hourly_df, year=int(yr), weather=weather)
        mat = rates if metric == "Injury Rate (%)" else counts
        if mat.size > 0:
            global_max = max(global_max, float(mat.max()))
    return global_max


# draw day-of-week x hour-of-day heatmap using imshow
def plot_temporal_heatmap(
    ax,
    hourly_df,
    year="ALL",
    metric="Total Crashes",
    weather="ALL",
    fixed_vmax=None,
    cbar=None,
):
    # clear old heatmap
    ax.clear()

    counts, rates = compute_heatmap_matrices(hourly_df, year=year, weather=weather)
    is_rate = (metric == "Injury Rate (%)")
    matrix = rates if is_rate else counts

    # determine min and max color scale limits
    vmax = fixed_vmax if fixed_vmax is not None else max(float(matrix.max()), 1.0)
    if is_rate and fixed_vmax is None and np.any(matrix > 0):
        # focus color range on active injury percentages for better contrast
        vmin = max(0.0, float(np.floor(matrix[matrix > 0].min())) - 1.0)
        if vmin >= vmax:
            vmin = 0.0
    elif is_rate and fixed_vmax is not None:
        vmin = 8.0 if vmax > 12.0 else 0.0
    else:
        vmin = 0.0

    # draw heatmap with sequential yellow-orange-red colormap
    im = ax.imshow(
        matrix,
        aspect="auto",
        cmap="YlOrRd",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )

    # set hour ticks every 2 hours on x axis and weekday names on y axis
    ax.set_xticks(np.arange(0, 24, 2))
    hour_labels = []
    for h in range(0, 24, 2):
        hour_labels.append(f"{h:02d}")
    ax.set_xticklabels(hour_labels, fontsize=8)
    ax.set_yticks(np.arange(7))
    ax.set_yticklabels(DAY_LABELS, fontsize=9)

    # draw white lines between cells using minor ticks (from matplotlib heatmap docs)
    ax.set_xticks(np.arange(25) - 0.5, minor=True)
    ax.set_yticks(np.arange(8) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=0.8)
    ax.tick_params(which="minor", bottom=False, left=False)

    # set axis labels and title
    year_tag = "All Years (2018-2026)" if year == "ALL" else f"Year {year}"
    weather_tag = "All Weather" if weather == "ALL" else weather.title()
    ax.set_xlabel("Hour of Day (00 = Midnight, 12 = Noon)")
    ax.set_ylabel("Day of Week")
    ax.set_title(f"{metric} Heatmap ({year_tag}, {weather_tag})", fontweight="bold")

    # create colorbar once or update existing one
    cbar_label = "Injury / Fatal Rate (%)" if is_rate else "Crash Count"
    if cbar is None:
        cbar = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    else:
        cbar.update_normal(im)
    cbar.set_label(cbar_label)

    return im, cbar, counts, rates


def main():
    # parse command line options
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--year", default="ALL")
    parser.add_argument("--weather", default="ALL")
    parser.add_argument("--metric", choices=["Total Crashes", "Injury Rate (%)"], default="Total Crashes")
    parser.add_argument("--save", default=None)
    args = parser.parse_args()

    # load data and create side-by-side preview figure
    monthly_df, hourly_df = load_temporal_data(args.data_dir)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    plot_temporal_trends(ax1, monthly_df, view_mode="Yearly", metric=args.metric, weather=args.weather)
    plot_temporal_heatmap(ax2, hourly_df, year=args.year, metric=args.metric, weather=args.weather)
    fig.tight_layout()

    # either save image to file or display window
    if args.save:
        fig.savefig(args.save, dpi=150)
        print("Saved preview chart to", args.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()
