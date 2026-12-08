"""Prepare the shared Chicago traffic crash dataset for visualization and analysis."""

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd


# Configuration
START_YEAR = 2018
CHUNK_SIZE = 50_000

SEVERITY = {
    'FATAL': 'Fatal',
    'INCAPACITATING INJURY': 'Injury',
    'NONINCAPACITATING INJURY': 'Injury',
    'REPORTED, NOT EVIDENT': 'Injury',
    'NO INDICATION OF INJURY': 'Non-injury',
}

SEASONS = {
    1: 'Winter', 2: 'Winter', 3: 'Spring',
    4: 'Spring', 5: 'Spring', 6: 'Summer',
    7: 'Summer', 8: 'Summer', 9: 'Fall',
    10: 'Fall', 11: 'Fall', 12: 'Winter',
}

CATEGORY_COLUMNS = [
    'weather_condition',
    'lighting_condition',
    'roadway_surface_cond',
    'most_severe_injury',
    'road_defect',
    'first_crash_type',
    'trafficway_type',
    'traffic_control_device',
]

SUMMARY_GROUPS = {
    'monthly_counts.csv': [
        'year', 'weather_condition', 'most_severe_injury', 'month',
    ],
    'hourly_counts.csv': [
        'year', 'weather_condition', 'most_severe_injury',
        'day_of_week', 'hour',
    ],
}


def filter_records(data, seen_ids, statistics):
    """Remove invalid identifiers, invalid dates, early records and duplicates."""
    crash_ids = data['crash_record_id'].str.strip()
    crash_dates = pd.to_datetime(
        data['crash_date'].str.strip(),
        format='%m/%d/%Y %I:%M:%S %p',
        errors='coerce',
    )

    invalid = (
        crash_ids.isna()
        | crash_ids.eq('').fillna(False)
        | crash_dates.isna()
    )
    before_start = ~invalid & crash_dates.dt.year.lt(START_YEAR)

    statistics['invalid id or date'] += int(invalid.sum())
    statistics['before 2018'] += int(before_start.sum())

    data = data.loc[~(invalid | before_start)].copy()
    data['crash_record_id'] = crash_ids.loc[data.index]
    data['crash_date'] = crash_dates.loc[data.index]

    duplicate = (
        data['crash_record_id'].isin(seen_ids)
        | data['crash_record_id'].duplicated()
    )
    statistics['duplicates'] += int(duplicate.sum())

    data = data.loc[~duplicate].copy()
    seen_ids.update(data['crash_record_id'])
    return data


def clean_categories(data):
    """Standardize text without replacing missing numerical values with zero."""
    excluded = {
        'crash_record_id', 'idot_control_no',
        'location', 'date_police_notified',
    }

    for column in data.select_dtypes(include='string').columns:
        if column not in excluded:
            values = data[column].str.strip().str.upper()
            data[column] = values.replace('', pd.NA)

    for column in CATEGORY_COLUMNS:
        data[column] = data[column].fillna('UNKNOWN')

    return data


def clean_numeric_columns(data, statistics):
    """Convert numeric fields and reject negative or fractional counts."""
    numeric_columns = [
        'posted_speed_limit', 'lane_cnt', 'street_no',
        'num_units', 'latitude', 'longitude',
    ]
    numeric_columns.extend(
        column for column in data.columns if column.startswith('injuries_')
    )

    for column in numeric_columns:
        original = data[column]
        values = pd.to_numeric(original, errors='coerce')

        if column not in ('latitude', 'longitude'):
            valid = values.ge(0) & values.mod(1).eq(0)
            values = values.where(valid)

        invalid = original.notna() & values.isna()
        statistics['invalid numeric ' + column] += int(invalid.sum())
        data[column] = values

    return data


def validate_coordinates(data, statistics):
    """Flag locations within approximate Chicago-area bounds.

    Keep records without usable coordinates for non-spatial analyses.
    This is a bounding-box check, not a city-boundary polygon test.
    """
    latitude_valid = data['latitude'].between(41.60, 42.05)
    longitude_valid = data['longitude'].between(-88.00, -87.50)
    has_location = (latitude_valid & longitude_valid).fillna(False)

    data['has_location'] = has_location

    for column in ['latitude', 'longitude', 'location']:
        data[column] = data[column].where(has_location)

    statistics['kept without coordinates'] += int((~has_location).sum())
    return data


def add_derived_features(data):
    """Create shared severity and time filters for the visualizations."""
    data['severity'] = data['most_severe_injury'].map(SEVERITY).fillna('Unknown')

    dates = data['crash_date'].dt
    data['year'] = dates.year
    data['month'] = dates.month
    data['day_of_week'] = dates.dayofweek + 1  # Monday = 1
    data['hour'] = dates.hour
    data['weekday'] = dates.day_name()
    data['is_weekend'] = dates.dayofweek.ge(5)
    data['season'] = dates.month.map(SEASONS)

    return data


def update_summaries(data, summaries):
    """Accumulate temporal counts across chunks."""
    for filename, columns in SUMMARY_GROUPS.items():
        counts = data.groupby(columns).size()
        summaries[filename].update(counts.to_dict())


def write_summaries(output, summaries, expected_count):
    for filename, columns in SUMMARY_GROUPS.items():
        records = [
            (*group, count)
            for group, count in summaries[filename].items()
        ]
        summary = pd.DataFrame(records, columns=columns + ['crash_count'])

        if summary['crash_count'].sum() != expected_count:
            raise ValueError(f'Count mismatch in {filename}')

        summary = summary.sort_values(columns)
        summary.to_csv(output / filename, index=False)


def write_reports(output, statistics, raw_missing, cleaned_missing,
                  year_counts, severity_counts, earliest, latest):
    """Save data-quality statistics and the observed date range."""
    missing_report = pd.DataFrame({
        'raw_missing': pd.Series(raw_missing),
        'cleaned_missing': pd.Series(cleaned_missing),
    })
    missing_report.rename_axis('column').to_csv(output / 'missing_values.csv')

    lines = []
    for label, count in statistics.items():
        lines.append(f'{label}: {count:,}')

    lines.extend([
        f'Date range: {earliest} to {latest}',
        f'Latest year may be incomplete: {latest.year}',
        f'Year counts: {dict(sorted(year_counts.items()))}',
        f'Severity counts: {dict(severity_counts)}',
    ])

    report = '\n'.join(lines)
    (output / 'cleaning_report.txt').write_text(report, encoding='utf-8')
    print(report)


def prepare(source, output):
    """Process the CSV or single-CSV ZIP without loading it all into memory."""
    output.mkdir(parents=True, exist_ok=True)

    seen_ids = set()
    statistics = Counter()
    raw_missing = Counter()
    cleaned_missing = Counter()
    year_counts = Counter()
    severity_counts = Counter()
    summaries = {name: Counter() for name in SUMMARY_GROUPS}

    first_chunk = True
    earliest = None
    latest = None
    temporary_file = output / 'crashes_cleaned.csv.tmp'

    with pd.read_csv(source, dtype='string', chunksize=CHUNK_SIZE) as chunks:
        for data in chunks:
            data.columns = data.columns.str.lower()
            statistics['read'] += len(data)
            raw_missing.update(data.isna().sum().to_dict())

            data = filter_records(data, seen_ids, statistics)
            if data.empty:
                continue

            data = clean_categories(data)
            data = clean_numeric_columns(data, statistics)
            data = validate_coordinates(data, statistics)
            data = add_derived_features(data)

            chunk_start = data['crash_date'].min()
            chunk_end = data['crash_date'].max()
            earliest = chunk_start if earliest is None else min(earliest, chunk_start)
            latest = chunk_end if latest is None else max(latest, chunk_end)

            statistics['kept'] += len(data)
            cleaned_missing.update(data.isna().sum().to_dict())
            year_counts.update(data['year'].value_counts().to_dict())
            severity_counts.update(data['severity'].value_counts().to_dict())
            update_summaries(data, summaries)

            data.to_csv(
                temporary_file,
                mode='w' if first_chunk else 'a',
                header=first_chunk,
                index=False,
            )
            first_chunk = False
            print(f"Read {statistics['read']:,} records", flush=True)

    if first_chunk:
        raise ValueError('No eligible records')

    accounted_for = sum(statistics[key] for key in [
        'invalid id or date', 'before 2018', 'duplicates', 'kept',
    ])
    if accounted_for != statistics['read']:
        raise ValueError('Record accounting mismatch')

    write_summaries(output, summaries, statistics['kept'])
    temporary_file.replace(output / 'crashes_cleaned.csv')

    write_reports(
        output, statistics, raw_missing, cleaned_missing,
        year_counts, severity_counts, earliest, latest,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Original CSV or ZIP file')
    parser.add_argument(
        '--output-dir', type=Path, default=Path('cleaned_crashes'),
        help='Directory for the shared cleaned dataset and reports',
    )
    args = parser.parse_args()
    prepare(args.source, args.output_dir)


if __name__ == '__main__':
    main()


# use this 
