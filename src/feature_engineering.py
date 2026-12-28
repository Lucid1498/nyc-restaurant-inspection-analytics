"""Chronological historical predictors and next-inspection candidate construction.

Every predictor uses information through its reference date. Future attributes
are retained only for target construction and audit, outside the allowlist.
The calculations preserve the reviewed reference notebook methodology.
"""

from collections import Counter

import numpy as np
import pandas as pd

from src.config import (
    DAY_KEY,
    INSPECTION_KEY,
    IDENTIFIER_COLUMNS,
    RECENT_SCORE_WINDOW,
    RECENT_VIOLATION_WINDOW,
    MIN_PRIOR_INSPECTION_DATES,
    FEATURE_AUDIT_SAMPLE_SIZE,
    RANDOM_STATE,
    STANDARD_GRADES,
)


# Predictor schema and documentation (ordered as in the reference analysis).



activity_features = [
    "historical_inspection_dates",
    "historical_inspection_count",
    "historical_coverage_days",
    "days_since_previous_inspection",
    "historical_mean_inspection_gap_days",
    "historical_events_per_inspection_day",
    "reference_month",
    "reference_quarter",
    "reference_weekday"
]


recent_score_features = [
    "recent_mean_score",
    "recent_score_std",
    "historical_previous_score",
    "historical_latest_score_change"
]

score_features = [
    "historical_scored_inspection_count",
    "historical_scored_days",
    "historical_score_availability",
    "historical_latest_score",
    "days_since_latest_score",
    "historical_mean_score",
    "historical_median_score",
    "historical_min_score",
    "historical_max_score",
    "historical_score_std",
    "historical_score_range"
] + recent_score_features


violation_features = [
    "historical_total_violations",
    "historical_total_critical_violations",
    "historical_total_noncritical_violations",
    "historical_total_unknown_criticality",
    "historical_inspections_with_critical",
    "historical_inspections_with_violations",
    "historical_mean_violations",
    "historical_mean_critical_violations",
    "historical_critical_inspection_rate",
    "historical_documented_violation_rate",
    "historical_critical_violation_share",
    "latest_day_mean_violations",
    "latest_day_mean_critical_violations",
    "latest_day_has_critical_violation",
    "recent_mean_violations",
    "recent_mean_critical_violations",
    "recent_critical_inspection_rate",
    "recent_vs_historical_violation_change"
]


recurrence_features = [
    "historical_unique_violation_codes",
    "historical_recurring_violation_codes",
    "latest_day_unique_violation_codes",
    "latest_day_repeated_violation_codes",
    "historical_recurring_code_share",
    "latest_day_repeated_code_share"
]


categorical_features = [
    "historical_boro",
    "historical_cuisine",
    "historical_latest_inspection_type"
]

context_features = [
    "latest_day_inspection_count"
]


# Organize explicitly approved predictor groups
feature_groups = {
    "Historical inspection activity":
        activity_features,

    "Historical scores":
        score_features,

    "Historical violations":
        violation_features,

    "Historical violation recurrence":
        recurrence_features,

    "Historical categorical characteristics":
        categorical_features,

    "Historical inspection context":
        context_features
}

# Construct explicit predictor allowlist
FEATURE_COLUMNS = [
    column
    for columns in feature_groups.values()
    for column in columns
]

NUMERIC_FEATURE_COLUMNS = [
    column
    for column in FEATURE_COLUMNS
    if column not in categorical_features
]

CATEGORICAL_FEATURE_COLUMNS = (
    categorical_features.copy()
)


# Specify future inspection attributes for target construction
future_attribute_mapping = {
    "reference_date":
        "target_inspection_date",

    "daily_inspection_count":
        "target_daily_inspection_count",

    "daily_inspection_type":
        "target_inspection_type",

    "single_event_id":
        "target_inspection_id",

    "single_event_score":
        "target_score",

    "single_event_grade":
        "target_recorded_grade"
}

TARGET_AUDIT_COLUMNS = list(
    future_attribute_mapping.values()
) + [
    "target_days_until_inspection"
]


# Associate each feature with its analytical group
feature_group_lookup = {
    column: group_name
    for group_name, columns
    in feature_groups.items()
    for column in columns
}


# Document predictor definitions
feature_descriptions = {
    "historical_inspection_dates":
        "Number of observed inspection dates through the reference date.",

    "historical_inspection_count":
        "Number of observed inspection events through the reference date.",

    "historical_coverage_days":
        "Days between first observed inspection and reference date.",

    "days_since_previous_inspection":
        "Days between the latest two observed inspection dates.",

    "historical_mean_inspection_gap_days":
        "Mean gap between observed historical inspection dates.",

    "historical_events_per_inspection_day":
        "Mean inspection events per observed historical inspection date.",

    "reference_month":
        "Calendar month of the historical reference date.",

    "reference_quarter":
        "Calendar quarter of the historical reference date.",

    "reference_weekday":
        "Weekday of the historical reference date.",

    "historical_scored_inspection_count":
        "Number of historical inspection events with usable scores.",

    "historical_scored_days":
        "Number of historical inspection dates with usable scores.",

    "historical_score_availability":
        "Fraction of historical inspection events with usable scores.",

    "historical_latest_score":
        "Mean score from the most recent scored inspection date.",

    "days_since_latest_score":
        "Days since the most recent scored inspection date.",

    "historical_mean_score":
        "Mean of historical inspection-day mean scores.",

    "historical_median_score":
        "Median of historical inspection-day mean scores.",

    "historical_min_score":
        "Minimum historical inspection-day mean score.",

    "historical_max_score":
        "Maximum historical inspection-day mean score.",

    "historical_score_std":
        "Sample standard deviation of historical inspection-day mean scores.",

    "historical_score_range":
        "Difference between maximum and minimum historical day mean scores.",

    "recent_mean_score":
        "Mean score across up to three most recent scored inspection days.",

    "recent_score_std":
        "Sample standard deviation across up to three recent scored days.",

    "historical_previous_score":
        "Mean score from the second most recent scored inspection day.",

    "historical_latest_score_change":
        "Difference between the two most recent available day mean scores.",

    "historical_total_violations":
        "Cumulative documented historical violation records.",

    "historical_total_critical_violations":
        "Cumulative documented critical violation records.",

    "historical_total_noncritical_violations":
        "Cumulative documented non-critical violation records.",

    "historical_total_unknown_criticality":
        "Cumulative violations with unknown criticality.",

    "historical_inspections_with_critical":
        "Historical inspection events containing documented critical violations.",

    "historical_inspections_with_violations":
        "Historical inspection events containing documented violations.",

    "historical_mean_violations":
        "Mean documented violation records per historical inspection event.",

    "historical_mean_critical_violations":
        "Mean documented critical violation records per historical inspection.",

    "historical_critical_inspection_rate":
        "Fraction of historical inspections with documented critical violations.",

    "historical_documented_violation_rate":
        "Fraction of historical inspections with documented violations.",

    "historical_critical_violation_share":
        "Fraction of historical documented violation records classified as critical.",

    "latest_day_mean_violations":
        "Mean documented violation records per event on the reference date.",

    "latest_day_mean_critical_violations":
        "Mean documented critical violations per event on the reference date.",

    "latest_day_has_critical_violation":
        "Indicator of documented critical violations on the reference date.",

    "recent_mean_violations":
        "Mean violation records per event across up to three recent inspection days.",

    "recent_mean_critical_violations":
        "Mean critical violation records per event across recent inspection days.",

    "recent_critical_inspection_rate":
        "Fraction of recent inspection events with documented critical violations.",

    "recent_vs_historical_violation_change":
        "Recent mean violations minus cumulative historical mean violations.",

    "historical_unique_violation_codes":
        "Number of distinct violation codes documented historically.",

    "historical_recurring_violation_codes":
        "Historical violation codes observed on at least two distinct dates.",

    "latest_day_unique_violation_codes":
        "Distinct documented violation codes on the reference date.",

    "latest_day_repeated_violation_codes":
        "Reference-date violation codes previously documented for the establishment.",

    "historical_recurring_code_share":
        "Fraction of distinct historical violation codes documented repeatedly.",

    "latest_day_repeated_code_share":
        "Fraction of reference-date codes previously documented.",

    "historical_boro":
        "Most recent available historical borough assignment.",

    "historical_cuisine":
        "Most recent available historical cuisine category.",

    "historical_latest_inspection_type":
        "Inspection type or mixed-type indicator on the reference date.",

    "latest_day_inspection_count":
        "Number of reconstructed inspection events on the reference date."
}


def build_documented_violations(df_clean, df_inspections):
    """Associate documented violations with reconstructed inspection events."""
    df_violations = df_clean.loc[
        df_clean["has_violation"]
    ].copy()

    df_violations = df_violations.merge(
        df_inspections[
            INSPECTION_KEY + ["inspection_id"]
        ],
        on=INSPECTION_KEY,
        how="left",
        validate="many_to_one"
    )

    assert df_violations["inspection_id"].notna().all()

    return df_violations


def build_inspection_days(df_inspections):
    """Aggregate same-day events and preserve ambiguous-target indicators."""
    # Sort inspection events chronologically
    historical_inspections = (
        df_inspections
        .sort_values(
            [
                "camis",
                "inspection_date",
                "inspection_type"
            ]
        )
        .copy()
    )

    # Aggregate inspection events by establishment and date
    inspection_days = (
        historical_inspections
        .groupby(
            DAY_KEY,
            sort=True
        )
        .agg(
            daily_inspection_count=(
                "inspection_id", "size"
            ),
            daily_scored_inspection_count=(
                "has_score", "sum"
            ),
            daily_mean_score=(
                "score", "mean"
            ),
            daily_min_score=(
                "score", "min"
            ),
            daily_max_score=(
                "score", "max"
            ),
            daily_violation_count=(
                "violation_record_count", "sum"
            ),
            daily_critical_violation_count=(
                "critical_violation_count", "sum"
            ),
            daily_noncritical_violation_count=(
                "noncritical_violation_count", "sum"
            ),
            daily_unknown_criticality_count=(
                "unknown_criticality_count", "sum"
            ),
            daily_inspections_with_critical=(
                "has_critical_violation", "sum"
            ),
            daily_inspections_with_violations=(
                "has_documented_violation", "sum"
            ),
            daily_boro=(
                "boro", "first"
            ),
            daily_cuisine=(
                "cuisine_description", "first"
            ),
            distinct_boroughs=(
                "boro", "nunique"
            ),
            distinct_cuisines=(
                "cuisine_description", "nunique"
            ),
            daily_inspection_type=(
                "inspection_type", "first"
            ),
            distinct_inspection_types=(
                "inspection_type", "nunique"
            ),
            single_event_score=(
                "score", "first"
            ),
            single_event_grade=(
                "grade", "first"
            ),
            single_event_id=(
                "inspection_id", "first"
            )
        )
        .reset_index()
    )

    # Identify inspection days containing multiple events
    inspection_days["multiple_daily_events"] = (
        inspection_days["daily_inspection_count"] > 1
    )

    # Invalidate conflicting daily establishment attributes
    inspection_days.loc[
        inspection_days["distinct_boroughs"] > 1,
        "daily_boro"
    ] = pd.NA

    inspection_days.loc[
        inspection_days["distinct_cuisines"] > 1,
        "daily_cuisine"
    ] = pd.NA

    # Represent mixed inspection purposes explicitly
    inspection_days.loc[
        inspection_days["distinct_inspection_types"] > 1,
        "daily_inspection_type"
    ] = "Multiple inspection types"

    # Target attributes are unambiguous only on single-event days
    multiple_events = inspection_days[
        "multiple_daily_events"
    ]

    inspection_days.loc[
        multiple_events,
        "single_event_score"
    ] = np.nan

    inspection_days.loc[
        multiple_events,
        [
            "single_event_grade",
            "single_event_id"
        ]
    ] = pd.NA

    inspection_days = (
        inspection_days
        .sort_values(DAY_KEY)
        .reset_index(drop=True)
    )

    # Validate inspection-day reconstruction
    assert not inspection_days[
        DAY_KEY
    ].duplicated().any()

    assert (
        inspection_days["daily_inspection_count"].sum()
        == len(df_inspections)
    )

    assert (
        inspection_days[
            "daily_violation_count"
        ].sum()
        == df_inspections[
            "violation_record_count"
        ].sum()
    )

    assert (
        inspection_days[
            "daily_critical_violation_count"
        ].sum()
        == df_inspections[
            "critical_violation_count"
        ].sum()
    )

    return inspection_days


def build_activity_features(inspection_days):
    """Construct cumulative inspection activity and reference timing."""
    # Initialize historical feature dataset
    df_historical_features = inspection_days.copy()

    # Rename the historical reference date
    df_historical_features = (
        df_historical_features.rename(
            columns={
                "inspection_date": "reference_date"
            }
        )
    )

    # Cumulative number of observed inspection dates
    df_historical_features[
        "historical_inspection_dates"
    ] = (
        df_historical_features
        .groupby("camis")
        .cumcount()
        + 1
    )

    # Cumulative number of inspection events
    df_historical_features[
        "historical_inspection_count"
    ] = (
        df_historical_features
        .groupby("camis")[
            "daily_inspection_count"
        ]
        .cumsum()
    )

    # First observed inspection date
    df_historical_features[
        "first_observed_inspection_date"
    ] = (
        df_historical_features
        .groupby("camis")[
            "reference_date"
        ]
        .transform("first")
    )

    # Previous historical inspection date
    df_historical_features[
        "previous_observed_inspection_date"
    ] = (
        df_historical_features
        .groupby("camis")[
            "reference_date"
        ]
        .shift(1)
    )

    # Observed historical coverage duration
    df_historical_features[
        "historical_coverage_days"
    ] = (
        df_historical_features["reference_date"]
        - df_historical_features[
            "first_observed_inspection_date"
        ]
    ).dt.days

    # Time between the latest two observed inspection dates
    df_historical_features[
        "days_since_previous_inspection"
    ] = (
        df_historical_features["reference_date"]
        - df_historical_features[
            "previous_observed_inspection_date"
        ]
    ).dt.days

    # Number of observed historical inspection gaps
    historical_gap_count = (
        df_historical_features[
            "historical_inspection_dates"
        ] - 1
    ).replace(0, np.nan)

    # Average time between observed inspection dates
    df_historical_features[
        "historical_mean_inspection_gap_days"
    ] = (
        df_historical_features[
            "historical_coverage_days"
        ]
        / historical_gap_count
    )

    # Average number of events per inspection day
    df_historical_features[
        "historical_events_per_inspection_day"
    ] = (
        df_historical_features[
            "historical_inspection_count"
        ]
        / df_historical_features[
            "historical_inspection_dates"
        ]
    )

    # Calendar information known at prediction time
    df_historical_features["reference_month"] = (
        df_historical_features[
            "reference_date"
        ].dt.month
    )

    df_historical_features["reference_quarter"] = (
        df_historical_features[
            "reference_date"
        ].dt.quarter
    )

    df_historical_features["reference_weekday"] = (
        df_historical_features[
            "reference_date"
        ].dt.day_of_week
    )

    return df_historical_features


def add_score_features(df_historical_features):
    """Add cumulative score availability and expanding statistics."""
    # Cumulative number of scored inspection events
    df_historical_features[
        "historical_scored_inspection_count"
    ] = (
        df_historical_features
        .groupby("camis")[
            "daily_scored_inspection_count"
        ]
        .cumsum()
    )

    # Identify scored inspection days
    df_historical_features[
        "daily_has_score"
    ] = (
        df_historical_features[
            "daily_mean_score"
        ].notna()
    )

    # Cumulative number of scored inspection days
    df_historical_features[
        "historical_scored_days"
    ] = (
        df_historical_features
        .groupby("camis")[
            "daily_has_score"
        ]
        .cumsum()
    )

    # Historical score availability
    df_historical_features[
        "historical_score_availability"
    ] = (
        df_historical_features[
            "historical_scored_inspection_count"
        ]
        / df_historical_features[
            "historical_inspection_count"
        ]
    )

    # Most recent available historical score
    df_historical_features[
        "historical_latest_score"
    ] = (
        df_historical_features
        .groupby("camis")[
            "daily_mean_score"
        ]
        .ffill()
    )

    # Most recent date containing a usable score
    df_historical_features[
        "latest_scored_date"
    ] = (
        df_historical_features[
            "reference_date"
        ]
        .where(
            df_historical_features[
                "daily_has_score"
            ]
        )
    )

    df_historical_features[
        "latest_scored_date"
    ] = (
        df_historical_features
        .groupby("camis")[
            "latest_scored_date"
        ]
        .ffill()
    )

    # Age of the most recent available score
    df_historical_features[
        "days_since_latest_score"
    ] = (
        df_historical_features["reference_date"]
        - df_historical_features[
            "latest_scored_date"
        ]
    ).dt.days

    # Define cumulative score statistics
    score_statistics = {
        "historical_mean_score": "mean",
        "historical_median_score": "median",
        "historical_min_score": "min",
        "historical_max_score": "max",
        "historical_score_std": "std"
    }

    # Calculate expanding statistics independently by restaurant
    for feature_name, statistic in score_statistics.items():

        df_historical_features[feature_name] = (
            df_historical_features
            .groupby("camis")[
                "daily_mean_score"
            ]
            .transform(
                lambda series:
                getattr(
                    series.expanding(min_periods=1),
                    statistic
                )()
            )
        )

    # Historical score range
    df_historical_features[
        "historical_score_range"
    ] = (
        df_historical_features[
            "historical_max_score"
        ]
        - df_historical_features[
            "historical_min_score"
        ]
    )

    return df_historical_features


def add_recent_score_features(df_historical_features):
    """Add recent scored-day dynamics without using future observations."""
    # Select inspection days containing usable scores
    scored_day_history = (
        df_historical_features.loc[
            df_historical_features["daily_has_score"],
            [
                "camis",
                "reference_date",
                "daily_mean_score"
            ]
        ]
        .copy()
    )

    # Mean of the most recent scored inspection days
    scored_day_history[
        "recent_mean_score"
    ] = (
        scored_day_history
        .groupby("camis")[
            "daily_mean_score"
        ]
        .transform(
            lambda series:
            series.rolling(
                window=RECENT_SCORE_WINDOW,
                min_periods=1
            ).mean()
        )
    )

    # Recent score variability
    scored_day_history[
        "recent_score_std"
    ] = (
        scored_day_history
        .groupby("camis")[
            "daily_mean_score"
        ]
        .transform(
            lambda series:
            series.rolling(
                window=RECENT_SCORE_WINDOW,
                min_periods=2
            ).std()
        )
    )

    # Most recent scored-history sequence position
    scored_day_history["scored_day_sequence"] = (
        scored_day_history
        .groupby("camis")
        .cumcount()
        + 1
    )

    # Previous available score
    scored_day_history[
        "historical_previous_score"
    ] = (
        scored_day_history
        .groupby("camis")[
            "daily_mean_score"
        ]
        .shift(1)
    )

    # Latest observed score change
    scored_day_history[
        "historical_latest_score_change"
    ] = (
        scored_day_history["daily_mean_score"]
        - scored_day_history[
            "historical_previous_score"
        ]
    )

    # Associate score statistics with their observation date
    recent_score_lookup = (
        scored_day_history[
            [
                "camis",
                "scored_day_sequence"
            ] + recent_score_features
        ]
        .rename(
            columns={
                "scored_day_sequence":
                    "historical_scored_days"
            }
        )
    )

    # Match each reference date to its latest available scored history
    df_historical_features = (
        df_historical_features.merge(
            recent_score_lookup,
            on=[
                "camis",
                "historical_scored_days"
            ],
            how="left",
            validate="many_to_one"
        )
        .sort_values(
            [
                "camis",
                "reference_date"
            ]
        )
        .reset_index(drop=True)
    )

    return df_historical_features


def add_violation_features(df_historical_features):
    """Add cumulative historical violation indicators."""
    # Map daily violation measures to cumulative features
    cumulative_violation_features = {
        "daily_violation_count":
            "historical_total_violations",

        "daily_critical_violation_count":
            "historical_total_critical_violations",

        "daily_noncritical_violation_count":
            "historical_total_noncritical_violations",

        "daily_unknown_criticality_count":
            "historical_total_unknown_criticality",

        "daily_inspections_with_critical":
            "historical_inspections_with_critical",

        "daily_inspections_with_violations":
            "historical_inspections_with_violations"
    }

    for daily_column, feature_column in (
        cumulative_violation_features.items()
    ):

        df_historical_features[feature_column] = (
            df_historical_features
            .groupby("camis")[daily_column]
            .cumsum()
        )

    historical_event_denominator = (
        df_historical_features[
            "historical_inspection_count"
        ]
    )

    # Mean documented violations per historical inspection
    df_historical_features[
        "historical_mean_violations"
    ] = (
        df_historical_features[
            "historical_total_violations"
        ]
        / historical_event_denominator
    )

    # Mean documented critical violations per historical inspection
    df_historical_features[
        "historical_mean_critical_violations"
    ] = (
        df_historical_features[
            "historical_total_critical_violations"
        ]
        / historical_event_denominator
    )

    # Fraction of historical inspections containing critical violations
    df_historical_features[
        "historical_critical_inspection_rate"
    ] = (
        df_historical_features[
            "historical_inspections_with_critical"
        ]
        / historical_event_denominator
    )

    # Fraction of historical inspections with documented violations
    df_historical_features[
        "historical_documented_violation_rate"
    ] = (
        df_historical_features[
            "historical_inspections_with_violations"
        ]
        / historical_event_denominator
    )

    # Fraction of documented violation records classified as critical
    df_historical_features[
        "historical_critical_violation_share"
    ] = (
        df_historical_features[
            "historical_total_critical_violations"
        ]
        / df_historical_features[
            "historical_total_violations"
        ].replace(0, np.nan)
    )

    return df_historical_features


def add_recent_violation_features(df_historical_features):
    """Add latest-day and recent-window violation indicators."""
    # Latest historical inspection-day violation characteristics
    df_historical_features[
        "latest_day_mean_violations"
    ] = (
        df_historical_features[
            "daily_violation_count"
        ]
        / df_historical_features[
            "daily_inspection_count"
        ]
    )

    df_historical_features[
        "latest_day_mean_critical_violations"
    ] = (
        df_historical_features[
            "daily_critical_violation_count"
        ]
        / df_historical_features[
            "daily_inspection_count"
        ]
    )

    df_historical_features[
        "latest_day_has_critical_violation"
    ] = (
        df_historical_features[
            "daily_critical_violation_count"
        ] > 0
    ).astype(int)

    # Calculate rolling totals over recent inspection days
    rolling_columns = {
        "daily_inspection_count":
            "_recent_inspection_count",

        "daily_violation_count":
            "_recent_violation_count",

        "daily_critical_violation_count":
            "_recent_critical_violation_count",

        "daily_inspections_with_critical":
            "_recent_inspections_with_critical"
    }

    for source_column, output_column in (
        rolling_columns.items()
    ):

        df_historical_features[output_column] = (
            df_historical_features
            .groupby("camis")[source_column]
            .transform(
                lambda series:
                series.rolling(
                    window=RECENT_VIOLATION_WINDOW,
                    min_periods=1
                ).sum()
            )
        )

    # Normalize recent violation measures by inspection event count
    df_historical_features[
        "recent_mean_violations"
    ] = (
        df_historical_features[
            "_recent_violation_count"
        ]
        / df_historical_features[
            "_recent_inspection_count"
        ]
    )

    df_historical_features[
        "recent_mean_critical_violations"
    ] = (
        df_historical_features[
            "_recent_critical_violation_count"
        ]
        / df_historical_features[
            "_recent_inspection_count"
        ]
    )

    df_historical_features[
        "recent_critical_inspection_rate"
    ] = (
        df_historical_features[
            "_recent_inspections_with_critical"
        ]
        / df_historical_features[
            "_recent_inspection_count"
        ]
    )

    # Difference between recent and long-term violation frequency
    df_historical_features[
        "recent_vs_historical_violation_change"
    ] = (
        df_historical_features[
            "recent_mean_violations"
        ]
        - df_historical_features[
            "historical_mean_violations"
        ]
    )

    # Remove temporary rolling calculation columns
    df_historical_features = (
        df_historical_features.drop(
            columns=list(
                rolling_columns.values()
            )
        )
    )

    return df_historical_features


def add_recurrence_features(df_historical_features, df_violations):
    """Track distinct and recurring codes through each reference date."""
    # Construct unique violation-code sets for each restaurant-date pair
    daily_violation_sets = (
        df_violations[
            [
                "camis",
                "inspection_date",
                "violation_code"
            ]
        ]
        .drop_duplicates()
        .groupby(
            [
                "camis",
                "inspection_date"
            ]
        )["violation_code"]
        .agg(set)
        .to_dict()
    )

    # Sequentially construct historical recurrence features
    recurrence_records = []

    for camis, restaurant_history in (
        df_historical_features.groupby(
            "camis",
            sort=False
        )
    ):

        code_date_counts = Counter()

        for row in restaurant_history[
            ["reference_date"]
        ].itertuples(index=False):

            reference_date = row.reference_date

            current_codes = set(
                daily_violation_sets.get(
                    (camis, reference_date),
                    set()
                )
            )
        

            # Codes documented before the current reference date
            previously_seen_codes = set(
                code_date_counts
            )

            repeated_current_codes = (
                current_codes
                & previously_seen_codes
            )

            # Update history using distinct codes from this date
            code_date_counts.update(current_codes)

            historical_unique_codes = len(
                code_date_counts
            )

            historical_recurring_codes = sum(
                count >= 2
                for count in code_date_counts.values()
            )

            recurrence_records.append({
                "camis": camis,

                "reference_date": reference_date,

                "historical_unique_violation_codes":
                    historical_unique_codes,

                "historical_recurring_violation_codes":
                    historical_recurring_codes,

                "latest_day_unique_violation_codes":
                    len(current_codes),

                "latest_day_repeated_violation_codes":
                    len(repeated_current_codes)
            })

    # Construct recurrence feature table
    historical_recurrence = pd.DataFrame(
        recurrence_records
    )

    # Integrate recurrence features
    df_historical_features = (
        df_historical_features.merge(
            historical_recurrence,
            on=[
                "camis",
                "reference_date"
            ],
            how="left",
            validate="one_to_one"
        )
        .sort_values(
            [
                "camis",
                "reference_date"
            ]
        )
        .reset_index(drop=True)
    )

    # Proportion of distinct historical codes observed repeatedly
    df_historical_features[
        "historical_recurring_code_share"
    ] = (
        df_historical_features[
            "historical_recurring_violation_codes"
        ]
        / df_historical_features[
            "historical_unique_violation_codes"
        ].replace(0, np.nan)
    )

    # Proportion of latest-day codes previously documented
    df_historical_features[
        "latest_day_repeated_code_share"
    ] = (
        df_historical_features[
            "latest_day_repeated_violation_codes"
        ]
        / df_historical_features[
            "latest_day_unique_violation_codes"
        ].replace(0, np.nan)
    )

    return df_historical_features


def add_context_features(df_historical_features):
    """Add historical categorical and reference-day context."""
    # Latest historically observed borough
    df_historical_features[
        "historical_boro"
    ] = (
        df_historical_features
        .groupby("camis")[
            "daily_boro"
        ]
        .ffill()
    )

    # Latest historically observed cuisine
    df_historical_features[
        "historical_cuisine"
    ] = (
        df_historical_features
        .groupby("camis")[
            "daily_cuisine"
        ]
        .ffill()
    )

    # Most recent historical inspection context
    df_historical_features[
        "historical_latest_inspection_type"
    ] = (
        df_historical_features[
            "daily_inspection_type"
        ]
    )

    # Number of events observed on the historical reference date
    df_historical_features[
        "latest_day_inspection_count"
    ] = (
        df_historical_features[
            "daily_inspection_count"
        ]
    )

    return df_historical_features


def build_prediction_candidates(df_historical_features):
    """Attach next-day target attributes separately from approved historical predictors."""
    # Associate each historical reference date with the next
    # observed inspection date for the same restaurant
    for source_column, target_column in (
        future_attribute_mapping.items()
    ):

        df_historical_features[target_column] = (
            df_historical_features
            .groupby("camis")[source_column]
            .shift(-1)
        )

    # Calculate realized future inspection gap for auditing only
    df_historical_features[
        "target_days_until_inspection"
    ] = (
        df_historical_features[
            "target_inspection_date"
        ]
        - df_historical_features[
            "reference_date"
        ]
    ).dt.days

    # Select observations with an observed future inspection date
    candidate_mask = (
        df_historical_features[
            "target_inspection_date"
        ].notna()
        & df_historical_features[
            "historical_inspection_dates"
        ].ge(MIN_PRIOR_INSPECTION_DATES)
    )

    # Construct supervised prediction candidates
    df_prediction_candidates = (
        df_historical_features.loc[
            candidate_mask,
            IDENTIFIER_COLUMNS
            + FEATURE_COLUMNS
            + TARGET_AUDIT_COLUMNS
        ]
        .copy()
        .reset_index(drop=True)
    )

    assert (
        df_prediction_candidates[
            "target_inspection_date"
        ]
        > df_prediction_candidates[
            "reference_date"
        ]
    ).all()

    return df_historical_features, df_prediction_candidates


def validate_historical_features(df_historical_features, df_prediction_candidates, df_inspections, df_violations):
    """Enforce chronological integrity, feature separation, and reconciliation."""
    # Validate uniqueness and chronological consistency
    assert not df_historical_features[
        IDENTIFIER_COLUMNS
    ].duplicated().any()

    assert not df_prediction_candidates[
        IDENTIFIER_COLUMNS
    ].duplicated().any()

    assert (
        df_prediction_candidates[
            "target_inspection_date"
        ]
        > df_prediction_candidates[
            "reference_date"
        ]
    ).all()

    assert df_prediction_candidates[
        "target_days_until_inspection"
    ].gt(0).all()

    # Each restaurant should have exactly one final observation
    # without a subsequent observed inspection date
    assert (
        df_historical_features[
            "target_inspection_date"
        ].isna().sum()
        == df_historical_features[
            "camis"
        ].nunique()
    )

    # Ensure historical event counts are valid
    assert (
        df_historical_features[
            "historical_inspection_count"
        ]
        >= df_historical_features[
            "historical_inspection_dates"
        ]
    ).all()

    assert (
        df_historical_features[
            "historical_scored_inspection_count"
        ]
        <= df_historical_features[
            "historical_inspection_count"
        ]
    ).all()

    assert (
        df_historical_features[
            "historical_scored_days"
        ]
        <= df_historical_features[
            "historical_inspection_dates"
        ]
    ).all()

    # Validate historical score dates
    known_score_date = (
        df_historical_features[
            "latest_scored_date"
        ].notna()
    )

    assert (
        df_historical_features.loc[
            known_score_date,
            "latest_scored_date"
        ]
        <= df_historical_features.loc[
            known_score_date,
            "reference_date"
        ]
    ).all()

    # Ensure predictor columns contain no target or identifier fields
    assert set(FEATURE_COLUMNS).isdisjoint(
        TARGET_AUDIT_COLUMNS
    )

    assert set(FEATURE_COLUMNS).isdisjoint(
        IDENTIFIER_COLUMNS
    )

    assert not any(
        column.startswith("target_")
        for column in FEATURE_COLUMNS
    )

    assert set(NUMERIC_FEATURE_COLUMNS).isdisjoint(
        CATEGORICAL_FEATURE_COLUMNS
    )

    assert (
        set(NUMERIC_FEATURE_COLUMNS)
        | set(CATEGORICAL_FEATURE_COLUMNS)
    ) == set(FEATURE_COLUMNS)

    # Validate normalized historical indicators
    historical_rate_columns = [
        "historical_score_availability",
        "historical_critical_inspection_rate",
        "historical_documented_violation_rate",
        "historical_critical_violation_share",
        "recent_critical_inspection_rate",
        "historical_recurring_code_share",
        "latest_day_repeated_code_share"
    ]

    for column in historical_rate_columns:

        observed_values = (
            df_historical_features[column]
            .dropna()
        )

        assert observed_values.between(
            0, 1
        ).all(), f"Invalid rate: {column}"

    # Validate violation recurrence relationships
    assert (
        df_historical_features[
            "historical_recurring_violation_codes"
        ]
        <= df_historical_features[
            "historical_unique_violation_codes"
        ]
    ).all()

    assert (
        df_historical_features[
            "latest_day_repeated_violation_codes"
        ]
        <= df_historical_features[
            "latest_day_unique_violation_codes"
        ]
    ).all()

    # Validate cumulative critical and non-critical records
    assert (
        df_historical_features[
            "historical_total_critical_violations"
        ]
        + df_historical_features[
            "historical_total_noncritical_violations"
        ]
        + df_historical_features[
            "historical_total_unknown_criticality"
        ]
        == df_historical_features[
            "historical_total_violations"
        ]
    ).all()

    # Validate cumulative statistics against final restaurant histories
    final_historical_observations = (
        df_historical_features
        .groupby("camis")
        .tail(1)
    )

    assert (
        final_historical_observations[
            "historical_inspection_count"
        ].sum()
        == len(df_inspections)
    )

    assert (
        final_historical_observations[
            "historical_total_violations"
        ].sum()
        == len(df_violations)
    )

    assert (
        final_historical_observations[
            "historical_total_critical_violations"
        ].sum()
        == df_inspections[
            "critical_violation_count"
        ].sum()
    )

    # Detect infinite numerical predictor values
    numeric_feature_values = (
        df_historical_features[
            NUMERIC_FEATURE_COLUMNS
        ]
        .to_numpy(
            dtype=float,
            na_value=np.nan
        )
    )

    assert not np.isinf(
        numeric_feature_values
    ).any()


def audit_historical_features(df_prediction_candidates, df_inspections, df_violations):
    """Independently recompute a reproducible sample of historical features."""
    feature_audit_sample = (
        df_prediction_candidates.sample(
            n=min(
                FEATURE_AUDIT_SAMPLE_SIZE,
                len(df_prediction_candidates)
            ),
            random_state=RANDOM_STATE
        )
    )

    assert not feature_audit_sample.empty

    # Prepare grouped source data for efficient verification
    inspection_lookup = {
        camis: group.copy()
        for camis, group
        in df_inspections.groupby("camis")
    }

    violation_lookup = {
        camis: group[
            [
                "inspection_date",
                "violation_code"
            ]
        ].drop_duplicates()

        for camis, group
        in df_violations.groupby("camis")
    }

    feature_audit_records = []

    for row in feature_audit_sample.itertuples(
        index=False
    ):

        # Independently select historical inspection events
        restaurant_events = inspection_lookup[
            row.camis
        ]

        historical_events = restaurant_events.loc[
            restaurant_events[
                "inspection_date"
            ] <= row.reference_date
        ]

        # Recalculate historical inspection-day means
        independently_scored_days = (
            historical_events
            .groupby("inspection_date")[
                "score"
            ]
            .mean()
            .dropna()
            .sort_index()
        )

        expected_mean_score = (
            independently_scored_days.mean()
        )

        expected_latest_score = (
            independently_scored_days.iloc[-1]
            if not independently_scored_days.empty
            else np.nan
        )

        expected_recent_mean = (
            independently_scored_days
            .tail(RECENT_SCORE_WINDOW)
            .mean()
        )

        # Independently recalculate violation recurrence
        restaurant_violations = violation_lookup.get(
            row.camis
        )

        if restaurant_violations is None:

            expected_unique_codes = 0
            expected_recurring_codes = 0

        else:

            prior_violations = (
                restaurant_violations.loc[
                    restaurant_violations[
                        "inspection_date"
                    ] <= row.reference_date
                ]
            )

            code_date_frequency = (
                prior_violations
                .groupby("violation_code")[
                    "inspection_date"
                ]
                .nunique()
            )

            expected_unique_codes = len(
                code_date_frequency
            )

            expected_recurring_codes = (
                code_date_frequency.ge(2).sum()
            )

        # Compare independent calculations with engineered features
        checks = {
            "inspection_count": (
                len(historical_events)
                == row.historical_inspection_count
            ),

            "inspection_dates": (
                historical_events[
                    "inspection_date"
                ].nunique()
                == row.historical_inspection_dates
            ),

            "historical_mean_score": np.isclose(
                expected_mean_score,
                row.historical_mean_score,
                equal_nan=True
            ),

            "latest_score": np.isclose(
                expected_latest_score,
                row.historical_latest_score,
                equal_nan=True
            ),

            "recent_mean_score": np.isclose(
                expected_recent_mean,
                row.recent_mean_score,
                equal_nan=True
            ),

            "documented_violations": (
                historical_events[
                    "violation_record_count"
                ].sum()
                == row.historical_total_violations
            ),

            "critical_violations": (
                historical_events[
                    "critical_violation_count"
                ].sum()
                == row.historical_total_critical_violations
            ),

            "unique_violation_codes": (
                expected_unique_codes
                == row.historical_unique_violation_codes
            ),

            "recurring_violation_codes": (
                expected_recurring_codes
                == row.historical_recurring_violation_codes
            )
        }

        for check_name, passed in checks.items():

            feature_audit_records.append({
                "check": check_name,
                "passed": bool(passed)
            })

    # Summarize independent feature validation
    feature_audit_results = pd.DataFrame(
        feature_audit_records
    )

    feature_audit_summary = (
        feature_audit_results
        .groupby("check")
        .agg(
            observations_checked=("passed", "size"),
            passed_checks=("passed", "sum")
        )
        .reset_index()
    )

    feature_audit_summary["failed_checks"] = (
        feature_audit_summary[
            "observations_checked"
        ]
        - feature_audit_summary[
            "passed_checks"
        ]
    )

    feature_audit_summary["pass_rate_pct"] = (
        feature_audit_summary[
            "passed_checks"
        ]
        / feature_audit_summary[
            "observations_checked"
        ]
        * 100
    )

    assert feature_audit_results[
        "passed"
    ].all(), "Independent feature verification failed."

    return feature_audit_results, feature_audit_summary


def build_feature_registry():
    """Return definitions for every approved predictor."""
    # Verify that every approved predictor is documented
    assert set(FEATURE_COLUMNS) == set(
        feature_descriptions
    )

    # Create feature registry
    historical_feature_registry = pd.DataFrame([
        {
            "feature": column,

            "feature_group":
                feature_group_lookup[column],

            "feature_type":
                "Categorical"
                if column in CATEGORICAL_FEATURE_COLUMNS
                else "Numerical",

            "description":
                feature_descriptions[column],

            "availability":
                "Through historical reference date",

            "modeling_role":
                "Candidate predictor"
        }

        for column in FEATURE_COLUMNS
    ])

    return historical_feature_registry
