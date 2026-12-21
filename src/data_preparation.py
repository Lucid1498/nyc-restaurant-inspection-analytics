"""Data cleaning and inspection reconstruction utilities."""

import hashlib

import numpy as np
import pandas as pd

from src.config import (
    VALID_BOROUGHS,
    STANDARD_GRADES,
    NYC_LATITUDE_BOUNDS,
    NYC_LONGITUDE_BOUNDS,
    INSPECTION_KEY
)


def clean_raw_data(df_raw):
    """Clean raw violation records and preserve the establishment inventory and cleaning audit."""

    date_columns = ["inspection_date", "grade_date", "record_date"]

    numerical_columns = ["score", "latitude", "longitude"]

    placeholder_date = pd.Timestamp("1900-01-01")

    df_clean = df_raw.copy()

    cleaning_audit = []

    def record_cleaning_step(
        step,
        action,
        affected_records,
        records_remaining
    ):
        """Record a data preparation operation."""

        cleaning_audit.append({
            "step": step,
            "action": action,
            "affected_records": int(affected_records),
            "records_remaining": int(records_remaining)
        })

    record_cleaning_step(
        "Initial dataset",
        "Create working copy",
        0,
        len(df_clean)
    )

    records_before = len(df_clean)

    df_clean = df_clean.drop_duplicates().copy()

    duplicates_removed = records_before - len(df_clean)

    record_cleaning_step(
        "Duplicate removal",
        "Remove exact duplicate rows",
        duplicates_removed,
        len(df_clean)
    )

    text_columns = df_clean.select_dtypes(
        include=["object", "string"]
    ).columns.tolist()

    for column in text_columns:

        df_clean[column] = (
            df_clean[column]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )

    df_clean["boro"] = (
        df_clean["boro"].str.title()
    )

    df_clean["grade"] = (
        df_clean["grade"].str.upper()
    )

    df_clean["violation_code"] = (
        df_clean["violation_code"].str.upper()
    )

    df_clean["critical_flag"] = (
        df_clean["critical_flag"].str.title()
    )

    for column in date_columns:

        df_clean[column] = pd.to_datetime(
            df_clean[column],
            format="mixed",
            errors="coerce"
        )

    for column in numerical_columns:

        df_clean[column] = pd.to_numeric(
            df_clean[column],
            errors="coerce"
        )

    df_restaurant_inventory = (
        df_clean.loc[
            df_clean["camis"].str.fullmatch(
                r"\d{8}", na=False
            ),
            [
                "camis",
                "boro",
                "cuisine_description"
            ]
        ]
        .drop_duplicates()
        .copy()
    )

    eligibility_checks = {
        "Invalid restaurant identifier": (
            lambda data:
            ~data["camis"].str.fullmatch(
                r"\d{8}", na=False
            )
        ),

        "Missing inspection date": (
            lambda data:
            data["inspection_date"].isna()
        ),

        "Placeholder inspection date": (
            lambda data:
            data["inspection_date"].eq(
                placeholder_date
            )
        ),

        "Missing inspection type": (
            lambda data:
            data["inspection_type"].isna()
        ),

        "Inspection date after record date": (
            lambda data:
            data["record_date"].notna()
            & (
                data["inspection_date"]
                > data["record_date"]
            )
        )
    }

    excluded_batches = []

    for reason, check in eligibility_checks.items():

        exclusion_mask = check(df_clean).fillna(False)

        affected = exclusion_mask.sum()

        if affected > 0:

            excluded = df_clean.loc[
                exclusion_mask
            ].copy()

            excluded["exclusion_reason"] = reason

            excluded_batches.append(excluded)

        df_clean = df_clean.loc[
            ~exclusion_mask
        ].copy()

        record_cleaning_step(
            reason,
            "Exclude from inspection-event dataset",
            affected,
            len(df_clean)
        )

    if excluded_batches:

        df_excluded = pd.concat(
            excluded_batches,
            ignore_index=True
        )

    else:

        df_excluded = pd.DataFrame(
            columns=[
                *df_clean.columns,
                "exclusion_reason"
            ]
        )

    invalid_score_mask = (
        df_clean["score"].notna()
        & (
            ~np.isfinite(df_clean["score"])
            | df_clean["score"].lt(0)
        )
    )

    df_clean.loc[
        invalid_score_mask,
        "score"
    ] = np.nan

    record_cleaning_step(
        "Score validity",
        "Replace negative or non-finite scores with missing",
        invalid_score_mask.sum(),
        len(df_clean)
    )

    invalid_boro_mask = (
        df_clean["boro"].notna()
        & ~df_clean["boro"].isin(VALID_BOROUGHS)
    )

    df_clean.loc[
        invalid_boro_mask,
        "boro"
    ] = pd.NA

    record_cleaning_step(
        "Borough validity",
        "Replace unexpected borough labels with missing",
        invalid_boro_mask.sum(),
        len(df_clean)
    )

    coordinate_pair_invalid = (
        df_clean["latitude"].isna()
        | df_clean["longitude"].isna()
        | df_clean["latitude"].eq(0)
        | df_clean["longitude"].eq(0)
        | ~df_clean["latitude"].between(-90, 90)
        | ~df_clean["longitude"].between(-180, 180)
    )

    df_clean.loc[
        coordinate_pair_invalid,
        ["latitude", "longitude"]
    ] = np.nan

    record_cleaning_step(
        "Coordinate validity",
        "Standardize invalid or incomplete coordinate pairs",
        coordinate_pair_invalid.sum(),
        len(df_clean)
    )

    df_clean["outside_nyc_bounds"] = (
        df_clean["latitude"].notna()
        & df_clean["longitude"].notna()
        & (
            ~df_clean["latitude"].between(
                *NYC_LATITUDE_BOUNDS
            )
            | ~df_clean["longitude"].between(
                *NYC_LONGITUDE_BOUNDS
            )
        )
    )

    df_clean["has_violation"] = (
        df_clean["violation_code"].notna()
    )

    df_clean["is_critical_violation"] = (
        df_clean["has_violation"]
        & df_clean["critical_flag"]
        .eq("Critical")
        .fillna(False)
    )

    df_clean["is_noncritical_violation"] = (
        df_clean["has_violation"]
        & df_clean["critical_flag"]
        .eq("Not Critical")
        .fillna(False)
    )

    df_clean["unknown_violation_criticality"] = (
        df_clean["has_violation"]
        & ~df_clean["is_critical_violation"]
        & ~df_clean["is_noncritical_violation"]
    )

    violation_indicator_summary = pd.DataFrame({
        "Indicator": [
            "Documented violation records",
            "Critical violation records",
            "Non-critical violation records",
            "Unknown violation criticality"
        ],
        "Count": [
            df_clean["has_violation"].sum(),
            df_clean["is_critical_violation"].sum(),
            df_clean["is_noncritical_violation"].sum(),
            df_clean["unknown_violation_criticality"].sum()
        ]
    })

    df_clean = df_clean.reset_index(drop=True)

    assert df_clean["camis"].str.fullmatch(
        r"\d{8}", na=False
    ).all()

    assert df_clean["inspection_date"].notna().all()

    assert not df_clean["inspection_date"].eq(
        placeholder_date
    ).any()

    assert df_clean["inspection_type"].notna().all()

    assert not df_clean["score"].lt(0).any()

    assert (
        len(df_raw)
        == len(df_clean)
        + len(df_excluded)
        + duplicates_removed
    ), "Cleaning record reconciliation failed."

    assert (
        df_clean["has_violation"].sum()
        ==
        df_clean["is_critical_violation"].sum()
        + df_clean["is_noncritical_violation"].sum()
        + df_clean["unknown_violation_criticality"].sum()
    ), "Violation indicator reconciliation failed."

    cleaning_audit_df = pd.DataFrame(cleaning_audit)

    cleaning_summary = pd.DataFrame({
        "Metric": [
            "Original records",
            "Exact duplicates removed",
            "Structurally excluded records",
            "Cleaned records",
            "Record retention percentage",
            "Restaurants in original inventory",
            "Restaurants with eligible inspection records"
        ],
        "Value": [
            len(df_raw),
            duplicates_removed,
            len(df_excluded),
            len(df_clean),
            round(len(df_clean) / len(df_raw) * 100, 2),
            df_restaurant_inventory["camis"].nunique(),
            df_clean["camis"].nunique()
        ]
    })

    return {
        "df_clean": df_clean,
        "df_excluded": df_excluded,
        "df_restaurant_inventory": df_restaurant_inventory,
        "cleaning_audit_df": cleaning_audit_df,
        "cleaning_summary": cleaning_summary,
        "violation_indicator_summary": violation_indicator_summary,
    }

def create_inspection_id(
    camis,
    inspection_date,
    inspection_type
):
    """Create a stable identifier from the candidate key."""

    key_string = (
        f"{camis}|"
        f"{inspection_date:%Y-%m-%d}|"
        f"{inspection_type}"
    )

    return hashlib.sha256(
        key_string.encode("utf-8")
    ).hexdigest()

def reconstruct_inspection_events(df_clean):
    """Reconstruct inspection events from cleaned violation records and invalidate conflicting attributes."""

    inspection_groups = df_clean.groupby(
        INSPECTION_KEY,
        sort=True,
        dropna=False
    )

    cleaned_key_audit = (
        inspection_groups
        .agg(
            raw_record_count=("camis", "size"),
            distinct_scores=("score", "nunique"),
            distinct_grades=("grade", "nunique"),
            distinct_boroughs=("boro", "nunique"),
            distinct_cuisines=(
                "cuisine_description", "nunique"
            ),
            distinct_grade_dates=(
                "grade_date", "nunique"
            ),
            distinct_actions=("action", "nunique")
        )
        .reset_index()
    )

    conflict_columns = [
        "distinct_scores",
        "distinct_grades",
        "distinct_boroughs",
        "distinct_cuisines",
        "distinct_grade_dates",
        "distinct_actions"
    ]

    inspection_conflict_summary = pd.DataFrame({
        "Attribute": conflict_columns,
        "Conflicting inspection groups": [
            cleaned_key_audit[column].gt(1).sum()
            for column in conflict_columns
        ]
    })

    df_inspections = (
        inspection_groups
        .agg(
            raw_record_count=("camis", "size"),

            boro=("boro", "first"),

            cuisine_description=(
                "cuisine_description", "first"
            ),

            score=("score", "first"),

            grade=("grade", "first"),

            grade_date=("grade_date", "first"),

            action=("action", "first"),

            record_date=("record_date", "max"),

            violation_record_count=(
                "has_violation", "sum"
            ),

            unique_violation_codes=(
                "violation_code", "nunique"
            ),

            critical_violation_count=(
                "is_critical_violation", "sum"
            ),

            noncritical_violation_count=(
                "is_noncritical_violation", "sum"
            ),

            unknown_criticality_count=(
                "unknown_violation_criticality", "sum"
            )
        )
        .reset_index()
    )

    df_inspections = df_inspections.merge(
        cleaned_key_audit.drop(
            columns="raw_record_count"
        ),
        on=INSPECTION_KEY,
        how="left",
        validate="one_to_one"
    )

    attribute_conflicts = {
        "score": "distinct_scores",
        "grade": "distinct_grades",
        "boro": "distinct_boroughs",
        "cuisine_description": "distinct_cuisines",
        "grade_date": "distinct_grade_dates",
        "action": "distinct_actions"
    }

    for attribute, conflict_count in (
        attribute_conflicts.items()
    ):

        conflict_mask = (
            df_inspections[conflict_count] > 1
        )

        df_inspections.loc[
            conflict_mask,
            attribute
        ] = (
            np.nan
            if attribute == "score"
            else pd.NaT
            if attribute == "grade_date"
            else pd.NA
        )

    df_inspections["score_conflict"] = (
        df_inspections["distinct_scores"] > 1
    )

    df_inspections["grade_conflict"] = (
        df_inspections["distinct_grades"] > 1
    )

    df_inspections["outcome_conflict"] = (
        df_inspections["score_conflict"]
        | df_inspections["grade_conflict"]
    )

    df_inspections["has_documented_violation"] = (
        df_inspections["violation_record_count"] > 0
    )

    df_inspections["has_critical_violation"] = (
        df_inspections["critical_violation_count"] > 0
    )

    df_inspections["has_unknown_criticality"] = (
        df_inspections["unknown_criticality_count"] > 0
    )

    violation_denominator = (
        df_inspections["violation_record_count"]
        .replace(0, np.nan)
    )

    df_inspections["critical_violation_share"] = (
        df_inspections["critical_violation_count"]
        / violation_denominator
    )

    df_inspections["has_score"] = (
        df_inspections["score"].notna()
    )

    df_inspections["has_recorded_grade"] = (
        df_inspections["grade"].notna()
    )

    df_inspections["has_standard_grade"] = (
        df_inspections["grade"].isin(STANDARD_GRADES)
    )

    df_inspections["inspection_year"] = (
        df_inspections["inspection_date"].dt.year
    )

    df_inspections["inspection_month"] = (
        df_inspections["inspection_date"].dt.month
    )

    df_inspections["inspection_quarter"] = (
        df_inspections["inspection_date"].dt.quarter
    )

    df_inspections["inspection_weekday"] = (
        df_inspections["inspection_date"].dt.day_name()
    )

    df_inspections["inspection_year_month"] = (
        df_inspections["inspection_date"]
        .dt.to_period("M")
        .astype(str)
    )

    df_inspections["inspection_id"] = [
        create_inspection_id(
            camis,
            inspection_date,
            inspection_type
        )
        for camis, inspection_date, inspection_type in (
            df_inspections[INSPECTION_KEY]
            .itertuples(index=False, name=None)
        )
    ]

    df_inspections = (
        df_inspections
        .sort_values(
            [
                "camis",
                "inspection_date",
                "inspection_type"
            ]
        )
        .reset_index(drop=True)
    )

    df_inspections["same_day_inspection_count"] = (
        df_inspections
        .groupby(
            ["camis", "inspection_date"]
        )["inspection_id"]
        .transform("size")
    )

    df_inspections["multiple_same_day_inspections"] = (
        df_inspections["same_day_inspection_count"] > 1
    )

    return {
        "df_inspections": df_inspections,
        "inspection_conflict_summary": inspection_conflict_summary,
    }

def summarize_restaurants(df_inspections):
    """Construct retrospective establishment-level descriptive statistics."""

    df_restaurants = (
        df_inspections
        .groupby("camis")
        .agg(
            inspection_count=(
                "inspection_id", "size"
            ),

            distinct_inspection_dates=(
                "inspection_date", "nunique"
            ),

            first_inspection_date=(
                "inspection_date", "min"
            ),

            latest_inspection_date=(
                "inspection_date", "max"
            ),

            scored_inspection_count=(
                "has_score", "sum"
            ),

            graded_inspection_count=(
                "has_standard_grade", "sum"
            ),

            mean_inspection_score=(
                "score", "mean"
            ),

            median_inspection_score=(
                "score", "median"
            ),

            total_violation_records=(
                "violation_record_count", "sum"
            ),

            total_critical_violation_records=(
                "critical_violation_count", "sum"
            ),

            inspections_with_critical_violations=(
                "has_critical_violation", "sum"
            )
        )
        .reset_index()
    )

    df_restaurants["observed_history_days"] = (
        df_restaurants["latest_inspection_date"]
        - df_restaurants["first_inspection_date"]
    ).dt.days

    df_restaurants["mean_violations_per_inspection"] = (
        df_restaurants["total_violation_records"]
        / df_restaurants["inspection_count"]
    )

    df_restaurants["critical_inspection_share"] = (
        df_restaurants["inspections_with_critical_violations"]
        / df_restaurants["inspection_count"]
    )

    return {
        "df_restaurants": df_restaurants,
    }

def validate_reconstruction(df_clean, df_inspections, df_restaurants):
    """Verify inspection reconstruction integrity and analytical record reconciliation."""

    assert df_inspections["inspection_id"].is_unique

    assert not df_inspections.duplicated(
        subset=INSPECTION_KEY
    ).any()

    assert df_restaurants["camis"].is_unique

    assert (
        df_inspections["raw_record_count"].sum()
        == len(df_clean)
    ), "Raw-record reconstruction mismatch."

    assert (
        df_inspections["violation_record_count"].sum()
        == df_clean["has_violation"].sum()
    ), "Violation count mismatch."

    assert (
        df_inspections["critical_violation_count"].sum()
        == df_clean["is_critical_violation"].sum()
    ), "Critical violation count mismatch."

    assert (
        df_inspections["violation_record_count"]
        ==
        df_inspections["critical_violation_count"]
        + df_inspections["noncritical_violation_count"]
        + df_inspections["unknown_criticality_count"]
    ).all()

    assert df_inspections.loc[
        df_inspections["score_conflict"],
        "score"
    ].isna().all()

    assert df_inspections.loc[
        df_inspections["grade_conflict"],
        "grade"
    ].isna().all()

    assert (
        df_restaurants["inspection_count"].sum()
        == len(df_inspections)
    )

def build_preparation_summary(df_raw, df_clean, df_inspections, df_restaurants):
    """Summarize reconstructed datasets and analytical granularity."""

    reconstruction_summary = pd.DataFrame({
        "Metric": [
            "Original raw records",
            "Cleaned raw records",
            "Documented violation records",
            "Reconstructed inspection events",
            "Restaurants with inspection history",
            "Inspections with valid scores",
            "Inspections with recorded grades",
            "Inspections with standard grades",
            "Inspection outcome conflicts",
            "Same-day inspection events",
            "Restaurants with at least 2 inspection dates",
            "Restaurants with at least 3 inspection dates",
            "Restaurants with at least 5 inspection dates"
        ],
        "Count": [
            len(df_raw),
            len(df_clean),
            df_clean["has_violation"].sum(),
            len(df_inspections),
            len(df_restaurants),
            df_inspections["has_score"].sum(),
            df_inspections["has_recorded_grade"].sum(),
            df_inspections["has_standard_grade"].sum(),
            df_inspections["outcome_conflict"].sum(),
            df_inspections["multiple_same_day_inspections"].sum(),
            df_restaurants[
                "distinct_inspection_dates"
            ].ge(2).sum(),
            df_restaurants[
                "distinct_inspection_dates"
            ].ge(3).sum(),
            df_restaurants[
                "distinct_inspection_dates"
            ].ge(5).sum()
        ]
    })

    analytical_levels = pd.DataFrame({
        "Analytical level": [
            "Original raw records",
            "Cleaned raw records",
            "Inspection events",
            "Restaurants with history"
        ],
        "Count": [
            len(df_raw),
            len(df_clean),
            len(df_inspections),
            len(df_restaurants)
        ]
    })

    return {
        "reconstruction_summary": reconstruction_summary,
        "analytical_levels": analytical_levels,
    }



def run_data_preparation(df_raw):
    """Execute the complete data preparation workflow."""

    results = clean_raw_data(df_raw)

    results.update(
        reconstruct_inspection_events(
            results["df_clean"]
        )
    )

    results.update(
        summarize_restaurants(
            results["df_inspections"]
        )
    )

    validate_reconstruction(
        df_clean=results["df_clean"],
        df_inspections=results["df_inspections"],
        df_restaurants=results["df_restaurants"]
    )

    results.update(
        build_preparation_summary(
            df_raw=df_raw,
            df_clean=results["df_clean"],
            df_inspections=results["df_inspections"],
            df_restaurants=results["df_restaurants"]
        )
    )

    return results
