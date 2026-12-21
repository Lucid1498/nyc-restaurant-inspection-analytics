"""Data quality and domain validation utilities."""

import numpy as np
import pandas as pd

from src.config import (
    VALID_BOROUGHS,
    STANDARD_GRADES,
    NYC_LATITUDE_BOUNDS,
    NYC_LONGITUDE_BOUNDS,
    INSPECTION_KEY
)


def validate_identifiers(df_raw):
    """Validate restaurant identifier completeness and format."""

    camis_values = df_raw["camis"].astype("string").str.strip()

    missing_camis = camis_values.isna() | camis_values.eq("")

    valid_camis_format = camis_values.str.fullmatch(
        r"\d{8}", na=False
    )

    invalid_camis = (
        ~missing_camis & ~valid_camis_format
    )

    identifier_validation = pd.DataFrame({
        "Validation check": [
            "Missing restaurant identifiers",
            "Unexpected identifier format",
            "Valid identifier format",
            "Unique non-null identifiers"
        ],
        "Count": [
            missing_camis.sum(),
            invalid_camis.sum(),
            valid_camis_format.sum(),
            camis_values.nunique()
        ]
    })

    return {
        "camis_values": camis_values,
        "valid_camis_format": valid_camis_format,
        "identifier_validation": identifier_validation,
    }

def validate_dates(df_raw):
    """Validate date parsing and chronological consistency."""

    date_columns = [
        "inspection_date",
        "grade_date",
        "record_date"
    ]

    parsed_dates = pd.DataFrame(index=df_raw.index)

    date_validation_records = []

    for column in date_columns:

        original_values = df_raw[column]

        parsed_values = pd.to_datetime(
            original_values,
            format="mixed",
            errors="coerce"
        )

        parsed_dates[column] = parsed_values

        parsing_failures = (
            original_values.notna()
            & parsed_values.isna()
        )

        valid_dates = parsed_values.dropna()

        date_validation_records.append({
            "variable": column,
            "missing_original": original_values.isna().sum(),
            "parsing_failures": parsing_failures.sum(),
            "successfully_parsed": parsed_values.notna().sum(),
            "minimum_date": valid_dates.min(),
            "maximum_date": valid_dates.max()
        })

    date_validation = pd.DataFrame(
        date_validation_records
    )

    placeholder_date = pd.Timestamp("1900-01-01")

    placeholder_inspections = (
        parsed_dates["inspection_date"]
        .eq(placeholder_date)
    )

    valid_inspection_dates = (
        parsed_dates["inspection_date"].notna()
        & ~placeholder_inspections
    )

    inspection_after_record = (
        valid_inspection_dates
        & parsed_dates["record_date"].notna()
        & (
            parsed_dates["inspection_date"]
            > parsed_dates["record_date"]
        )
    )

    grade_before_inspection = (
        valid_inspection_dates
        & parsed_dates["grade_date"].notna()
        & (
            parsed_dates["grade_date"]
            < parsed_dates["inspection_date"]
        )
    )

    grade_after_record = (
        parsed_dates["grade_date"].notna()
        & parsed_dates["record_date"].notna()
        & (
            parsed_dates["grade_date"]
            > parsed_dates["record_date"]
        )
    )

    date_consistency_summary = pd.DataFrame({
        "Validation check": [
            "Placeholder inspection dates",
            "Non-placeholder parsed inspection dates",
            "Inspection date after record date",
            "Grade date before inspection date",
            "Grade date after record date"
        ],
        "Affected records": [
            placeholder_inspections.sum(),
            valid_inspection_dates.sum(),
            inspection_after_record.sum(),
            grade_before_inspection.sum(),
            grade_after_record.sum()
        ]
    })

    return {
        "parsed_dates": parsed_dates,
        "valid_inspection_dates": valid_inspection_dates,
        "inspection_after_record": inspection_after_record,
        "date_validation": date_validation,
        "date_consistency_summary": date_consistency_summary,
    }

def validate_scores(df_raw):
    """Assess inspection score validity and unusual values."""

    score_numeric = pd.to_numeric(
        df_raw["score"],
        errors="coerce"
    )

    score_parse_failures = (
        df_raw["score"].notna()
        & score_numeric.isna()
    )

    nonfinite_scores = (
        score_numeric.notna()
        & ~np.isfinite(score_numeric)
    )

    negative_scores = score_numeric.lt(0)

    fractional_scores = (
        score_numeric.notna()
        & np.isfinite(score_numeric)
        & score_numeric.mod(1).ne(0)
    )

    high_scores = score_numeric.gt(100)

    score_validation = pd.DataFrame({
        "Validation check": [
            "Missing original scores",
            "Non-numeric scores",
            "Non-finite scores",
            "Negative scores",
            "Fractional scores",
            "Scores equal to zero",
            "Scores above 100"
        ],
        "Affected records": [
            df_raw["score"].isna().sum(),
            score_parse_failures.sum(),
            nonfinite_scores.sum(),
            negative_scores.sum(),
            fractional_scores.sum(),
            score_numeric.eq(0).sum(),
            high_scores.sum()
        ]
    })

    high_score_records = df_raw.loc[
        high_scores,
        [
            "camis",
            "inspection_date",
            "inspection_type",
            "score",
            "grade",
            "critical_flag",
            "violation_code"
        ]
    ]

    high_score_type_summary = (
        high_score_records["inspection_type"]
        .value_counts(dropna=False)
        .rename("record_count")
        .reset_index()
    )

    return {
        "score_numeric": score_numeric,
        "score_validation": score_validation,
        "high_score_records": high_score_records,
        "high_score_type_summary": high_score_type_summary,
    }

def validate_geography(df_raw):
    """Validate borough categories and geographic coordinates."""

    boro_values = (
        df_raw["boro"]
        .astype("string")
        .str.strip()
        .str.title()
    )

    missing_boro = (
        boro_values.isna()
        | boro_values.eq("")
    )

    invalid_boro = (
        ~missing_boro
        & ~boro_values.isin(VALID_BOROUGHS)
    )

    borough_validation = pd.DataFrame({
        "Validation check": [
            "Missing borough",
            "Unexpected borough category",
            "Recognized borough"
        ],
        "Affected records": [
            missing_boro.sum(),
            invalid_boro.sum(),
            boro_values.isin(VALID_BOROUGHS).sum()
        ]
    })

    latitude_numeric = pd.to_numeric(
        df_raw["latitude"],
        errors="coerce"
    )

    longitude_numeric = pd.to_numeric(
        df_raw["longitude"],
        errors="coerce"
    )

    missing_coordinates = (
        latitude_numeric.isna()
        | longitude_numeric.isna()
    )

    zero_coordinates = (
        latitude_numeric.eq(0)
        | longitude_numeric.eq(0)
    )

    invalid_global_coordinates = (
        ~missing_coordinates
        & (
            ~latitude_numeric.between(-90, 90)
            | ~longitude_numeric.between(-180, 180)
        )
    )

    outside_nyc_bounds = (
        ~missing_coordinates
        & ~zero_coordinates
        & ~invalid_global_coordinates
        & (
            ~latitude_numeric.between(
                *NYC_LATITUDE_BOUNDS
            )
            | ~longitude_numeric.between(
                *NYC_LONGITUDE_BOUNDS
            )
        )
    )

    coordinate_validation = pd.DataFrame({
        "Validation check": [
            "Missing coordinate pair",
            "Zero-valued coordinates",
            "Invalid global coordinate range",
            "Outside approximate NYC bounds"
        ],
        "Affected records": [
            missing_coordinates.sum(),
            zero_coordinates.sum(),
            invalid_global_coordinates.sum(),
            outside_nyc_bounds.sum()
        ]
    })

    return {
        "boro_values": boro_values,
        "borough_validation": borough_validation,
        "coordinate_validation": coordinate_validation,
    }

def validate_grades(df_raw, score_numeric):
    """Assess inspection grades and their relationship with scores."""

    grade_values = (
        df_raw["grade"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    grade_validation = (
        grade_values
        .value_counts(dropna=False)
        .rename_axis("grade")
        .reset_index(name="record_count")
    )

    grade_validation["record_pct"] = (
        grade_validation["record_count"]
        / len(df_raw) * 100
    )

    grade_availability = (
        df_raw.assign(
            has_standard_grade=grade_values.isin(
                STANDARD_GRADES
            ),
            has_recorded_grade=grade_values.notna()
        )
        .groupby("inspection_type", dropna=False)
        .agg(
            raw_records=("camis", "size"),
            recorded_grade_records=(
                "has_recorded_grade", "sum"
            ),
            standard_grade_records=(
                "has_standard_grade", "sum"
            )
        )
    )

    grade_availability["standard_grade_pct"] = (
        grade_availability["standard_grade_records"]
        / grade_availability["raw_records"] * 100
    )

    grade_availability = grade_availability.sort_values(
        "raw_records",
        ascending=False
    )

    grade_score_summary = (
        pd.DataFrame({
            "grade": grade_values,
            "score": score_numeric
        })
        .loc[
            lambda data: data["grade"].isin(
                STANDARD_GRADES
            )
        ]
        .groupby("grade")["score"]
        .agg([
            "count",
            "min",
            "median",
            "mean",
            "max"
        ])
    )

    grade_type_crosstab = pd.crosstab(
        df_raw["inspection_type"],
        grade_values
    )

    return {
        "grade_values": grade_values,
        "grade_validation": grade_validation,
        "grade_availability": grade_availability,
        "grade_score_summary": grade_score_summary,
        "grade_type_crosstab": grade_type_crosstab,
    }

def validate_violations(df_raw):
    """Assess violation record and critical flag consistency."""

    violation_codes = (
        df_raw["violation_code"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    violation_descriptions = (
        df_raw["violation_description"]
        .astype("string")
        .str.strip()
    )

    critical_flags = (
        df_raw["critical_flag"]
        .astype("string")
        .str.strip()
        .str.title()
    )

    missing_violation_code = (
        violation_codes.isna()
        | violation_codes.eq("")
    )

    missing_violation_description = (
        violation_descriptions.isna()
        | violation_descriptions.eq("")
    )

    critical_without_code = (
        critical_flags.eq("Critical").fillna(False)
        & missing_violation_code
    )

    violation_validation = pd.DataFrame({
        "Validation check": [
            "Missing violation code",
            "Missing violation description",
            "Violation code without description",
            "Description without violation code",
            "Critical flag without violation code"
        ],
        "Affected records": [
            missing_violation_code.sum(),
            missing_violation_description.sum(),
            (
                ~missing_violation_code
                & missing_violation_description
            ).sum(),
            (
                missing_violation_code
                & ~missing_violation_description
            ).sum(),
            critical_without_code.sum()
        ]
    })

    return {
        "violation_codes": violation_codes,
        "critical_flags": critical_flags,
        "violation_validation": violation_validation,
    }

def validate_inspection_keys(df_raw, camis_values, parsed_dates, score_numeric, grade_values, valid_camis_format, valid_inspection_dates, inspection_after_record):
    """Assess candidate inspection key completeness and consistency."""

    key_validation_df = pd.DataFrame({
        "camis": camis_values,
        "inspection_date": parsed_dates["inspection_date"],
        "inspection_type": (
            df_raw["inspection_type"]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        ),
        "score": score_numeric,
        "grade": grade_values.replace("", pd.NA)
    })

    key_validation_df = key_validation_df.loc[
        valid_camis_format
        & valid_inspection_dates
        & ~inspection_after_record
        & key_validation_df["inspection_type"].notna()
    ].copy()

    inspection_key_audit = (
        key_validation_df
        .groupby(INSPECTION_KEY)
        .agg(
            raw_record_count=("camis", "size"),
            distinct_scores=("score", "nunique"),
            distinct_grades=("grade", "nunique")
        )
        .reset_index()
    )

    inspection_key_audit["score_conflict"] = (
        inspection_key_audit["distinct_scores"] > 1
    )

    inspection_key_audit["grade_conflict"] = (
        inspection_key_audit["distinct_grades"] > 1
    )

    key_validation_summary = pd.DataFrame({
        "Metric": [
            "Eligible raw records",
            "Candidate inspection events",
            "Single-record inspection groups",
            "Multi-record inspection groups",
            "Groups with conflicting scores",
            "Groups with conflicting grades",
            "Groups with no recorded score",
            "Groups with no recorded grade"
        ],
        "Count": [
            len(key_validation_df),
            len(inspection_key_audit),
            inspection_key_audit[
                "raw_record_count"
            ].eq(1).sum(),
            inspection_key_audit[
                "raw_record_count"
            ].gt(1).sum(),
            inspection_key_audit["score_conflict"].sum(),
            inspection_key_audit["grade_conflict"].sum(),
            inspection_key_audit[
                "distinct_scores"
            ].eq(0).sum(),
            inspection_key_audit[
                "distinct_grades"
            ].eq(0).sum()
        ]
    })

    return {
        "inspection_key_audit": inspection_key_audit,
        "key_validation_summary": key_validation_summary,
    }

def build_validation_report(identifier_validation, date_consistency_summary, score_validation, borough_validation, coordinate_validation, violation_validation):
    """Consolidate individual data quality validation checks."""

    validation_report = pd.concat(
        [
            identifier_validation.rename(
                columns={"Count": "Affected records"}
            ).assign(category="Identifiers"),

            date_consistency_summary.assign(
                category="Dates"
            ),

            score_validation.assign(
                category="Scores"
            ),

            borough_validation.assign(
                category="Borough"
            ),

            coordinate_validation.assign(
                category="Coordinates"
            ),

            violation_validation.assign(
                category="Violations"
            )
        ],
        ignore_index=True
    )

    validation_report = validation_report[
        [
            "category",
            "Validation check",
            "Affected records"
        ]
    ]

    return {
        "validation_report": validation_report,
    }



def run_data_validation(df_raw):
    """Execute the complete raw-data validation workflow."""

    results = {}

    results.update(validate_identifiers(df_raw))
    results.update(validate_dates(df_raw))
    results.update(validate_scores(df_raw))
    results.update(validate_geography(df_raw))

    results.update(
        validate_grades(
            df_raw,
            results["score_numeric"]
        )
    )

    results.update(validate_violations(df_raw))

    results.update(
        validate_inspection_keys(
            df_raw=df_raw,
            camis_values=results["camis_values"],
            parsed_dates=results["parsed_dates"],
            score_numeric=results["score_numeric"],
            grade_values=results["grade_values"],
            valid_camis_format=results["valid_camis_format"],
            valid_inspection_dates=results["valid_inspection_dates"],
            inspection_after_record=results["inspection_after_record"]
        )
    )

    results.update(
        build_validation_report(
            identifier_validation=results["identifier_validation"],
            date_consistency_summary=results["date_consistency_summary"],
            score_validation=results["score_validation"],
            borough_validation=results["borough_validation"],
            coordinate_validation=results["coordinate_validation"],
            violation_validation=results["violation_validation"]
        )
    )

    return results
