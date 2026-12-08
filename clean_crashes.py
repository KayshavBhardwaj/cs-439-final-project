# dont use this one 
import argparse
from collections import Counter
from pathlib import Path
from uuid import uuid4

import pandas as pd


# Select source columns
INPUT_COLUMNS = [
    "CRASH_RECORD_ID",
    "CRASH_DATE",
    "WEATHER_CONDITION",
    "MOST_SEVERE_INJURY",
    "LATITUDE",
    "LONGITUDE",
]
# Define summary groups
CATEGORY_COLUMNS = ["weather_condition", "most_severe_injury"]
FILTER_COLUMNS = ["year", *CATEGORY_COLUMNS]
GROUPS = {
    "monthly_counts.csv": [*FILTER_COLUMNS, "month"],
    "hourly_counts.csv": [*FILTER_COLUMNS, "day_of_week", "hour"],
}


def clean_chunk(chunk, seen_ids, stats):
    # Normalize headers
    chunk.columns = chunk.columns.str.lower()
    # Parse crash dates
    crash_id = chunk["crash_record_id"].str.strip()
    date = pd.to_datetime(
        chunk["crash_date"].str.strip(),
        format="%m/%d/%Y %I:%M:%S %p",
        errors="coerce",
    )
    # Filter invalid and pre-2018
    invalid = crash_id.isna() | crash_id.eq("") | date.isna()
    old = ~invalid & date.dt.year.lt(2018)
    stats["invalid"] += int(invalid.sum())
    stats["before 2018"] += int(old.sum())
    keep = ~(invalid | old)
    cleaned = chunk.loc[keep].copy()
    cleaned["crash_record_id"] = crash_id.loc[keep]
    cleaned["crash_date"] = date.loc[keep]

    # Remove duplicate crashes
    ids = cleaned["crash_record_id"]
    duplicate = ids.isin(seen_ids) | ids.duplicated()
    stats["duplicates"] += int(duplicate.sum())
    cleaned = cleaned.loc[~duplicate].copy()
    seen_ids.update(cleaned["crash_record_id"])

    # Fill missing categories
    for column in CATEGORY_COLUMNS:
        values = cleaned[column].str.strip().str.upper()
        cleaned[column] = values.replace("", pd.NA).fillna("UNKNOWN")

    # Validate map coordinates
    lat = pd.to_numeric(cleaned["latitude"], errors="coerce")
    lon = pd.to_numeric(cleaned["longitude"], errors="coerce")
    has_location = lat.between(-90, 90) & lon.between(-180, 180)
    has_location = (has_location & ~(lat.eq(0) & lon.eq(0))).fillna(False)
    cleaned["latitude"] = lat.where(has_location)
    cleaned["longitude"] = lon.where(has_location)
    cleaned["has_location"] = has_location
    stats["kept"] += len(cleaned)
    stats["kept without coordinates"] += int((~has_location).sum())

    # Derive time fields
    dates = cleaned["crash_date"].dt
    cleaned["year"] = dates.year
    cleaned["month"] = dates.month
    cleaned["day_of_week"] = dates.day_of_week + 1  # Monday=1, sunday= 7
    cleaned["hour"] = dates.hour
    return cleaned


def clean_csv(source, output_dir):
    cleaned_name = "crashes_cleaned.csv"
    filenames = [cleaned_name, *GROUPS]
    output_dir.mkdir(parents=True, exist_ok=True)
    seen_ids = set()
    stats = Counter()
    counts = {name: Counter() for name in GROUPS}
    staging = output_dir / f".crashes-{uuid4().hex}"
    staging.mkdir()
    try:
        #cleans in chunks
        with (staging / cleaned_name).open("w", encoding="utf-8", newline="") as output:
            with pd.read_csv(
                source, usecols=INPUT_COLUMNS, dtype="string", chunksize=100_000
            ) as chunks:
                for index, chunk in enumerate(chunks):
                    stats["read"] += len(chunk)
                    cleaned = clean_chunk(chunk, seen_ids, stats)
                    cleaned.to_csv(output, index=False, header=index == 0)
                    for name, keys in GROUPS.items():
                        counts[name].update(cleaned.groupby(keys).size().to_dict())

        # Write grouped summaries
        for name, keys in GROUPS.items():
            summary = pd.DataFrame.from_records(
                ((*group, count) for group, count in counts[name].items()),
                columns=[*keys, "crash_count"],
            )
            summary.sort_values(keys).to_csv(staging / name, index=False)

        for name in filenames:
            (staging / name).replace(output_dir / name)
    finally:
        for name in filenames:
            (staging / name).unlink(missing_ok=True)
        staging.rmdir()

    # Print cleaning summary
    for label in ("read", "invalid", "before 2018", "duplicates", "kept", "kept without coordinates"):
        print(f"{label.capitalize()}: {stats[label]:,}")
    print(f"Output directory: {output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Chicago Traffic Crashes export")
    parser.add_argument("--output-dir", type=Path, default=Path("cleaned_crashes"))
    args = parser.parse_args()
    try:
        clean_csv(args.source, args.output_dir)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Cleaning failed: {error}\n")


if __name__ == "__main__":
    main()
