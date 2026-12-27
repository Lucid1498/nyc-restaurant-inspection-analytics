"""Tests for cleaning and violation-to-inspection reconstruction."""

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.data_preparation import (
    clean_raw_data,
    create_inspection_id,
    reconstruct_inspection_events,
    summarize_restaurants,
    validate_reconstruction,
)


def raw_record(**changes):
    record = {
        "camis": "12345678",
        "inspection_date": "2024-01-01",
        "grade_date": "2024-01-01",
        "record_date": "2025-01-01",
        "inspection_type": "Cycle Inspection / Initial Inspection",
        "score": 12,
        "grade": "A",
        "boro": "Brooklyn",
        "cuisine_description": "Synthetic cuisine",
        "action": "Synthetic action",
        "latitude": 40.65,
        "longitude": -73.95,
        "violation_code": "01A",
        "critical_flag": "Critical",
    }
    record.update(changes)
    return record


def test_cleaning_reconciles_duplicates_exclusions_and_inventory():
    good = raw_record()
    raw = pd.DataFrame([
        good, good.copy(),
        raw_record(camis="bad"),
        raw_record(camis="87654321", inspection_date="1900-01-01"),
        raw_record(camis="11111111", inspection_date="invalid"),
        raw_record(camis="22222222", inspection_type=""),
        raw_record(camis="33333333", inspection_date="2025-02-01"),
    ])
    original = raw.copy(deep=True)
    result = clean_raw_data(raw)
    assert len(result["df_clean"]) == 1
    assert len(result["df_excluded"]) == 5
    assert result["df_restaurant_inventory"]["camis"].nunique() == 5
    assert set(result["df_excluded"]["exclusion_reason"]) == {
        "Invalid restaurant identifier", "Placeholder inspection date",
        "Missing inspection date", "Missing inspection type",
        "Inspection date after record date",
    }
    assert_frame_equal(raw, original)


def test_invalid_scores_and_coordinates_are_missing_not_dropped():
    raw = pd.DataFrame([
        raw_record(score=-1, latitude=0, boro="Unknown"),
        raw_record(inspection_date="2024-02-01", score=np.inf, longitude=200),
        raw_record(inspection_date="2024-03-01", score=105),
    ])
    cleaned = clean_raw_data(raw)["df_clean"]
    assert len(cleaned) == 3
    assert cleaned["score"].iloc[:2].isna().all()
    assert cleaned.loc[:1, ["latitude", "longitude"]].isna().all().all()
    assert pd.isna(cleaned.loc[0, "boro"])
    assert cleaned.loc[2, "score"] == 105


def test_violation_criticality_counts_and_inspection_reconstruction():
    raw = pd.DataFrame([
        raw_record(),
        raw_record(violation_code="02B", critical_flag="Not Critical"),
        raw_record(violation_code="03C", critical_flag="Unknown"),
        raw_record(inspection_date="2024-02-01", violation_code=None),
    ])
    cleaned = clean_raw_data(raw)["df_clean"]
    inspections = reconstruct_inspection_events(cleaned)["df_inspections"]
    restaurants = summarize_restaurants(inspections)["df_restaurants"]
    validate_reconstruction(cleaned, inspections, restaurants)
    first = inspections.iloc[0]
    assert len(inspections) == 2
    assert first["raw_record_count"] == 3
    assert first["violation_record_count"] == 3
    assert first["unique_violation_codes"] == 3
    assert first["critical_violation_count"] == 1
    assert first["noncritical_violation_count"] == 1
    assert first["unknown_criticality_count"] == 1
    assert inspections.iloc[1]["violation_record_count"] == 0
    assert restaurants.iloc[0]["inspection_count"] == 2


def test_conflicting_inspection_scores_and_grades_are_invalidated():
    raw = pd.DataFrame([
        raw_record(score=12, grade="A"),
        raw_record(score=22, grade="B", violation_code="02B"),
    ])
    cleaned = clean_raw_data(raw)["df_clean"]
    inspection = reconstruct_inspection_events(cleaned)["df_inspections"].iloc[0]
    assert bool(inspection["score_conflict"])
    assert bool(inspection["grade_conflict"])
    assert bool(inspection["outcome_conflict"])
    assert pd.isna(inspection["score"])
    assert pd.isna(inspection["grade"])


def test_inspection_identifier_is_deterministic_and_key_specific():
    date = pd.Timestamp("2024-01-01")
    reference = create_inspection_id("12345678", date, "Initial")
    assert reference == create_inspection_id("12345678", date, "Initial")
    assert len(reference) == 64
    assert reference != create_inspection_id("87654321", date, "Initial")
    assert reference != create_inspection_id("12345678", date, "Re-inspection")
    assert reference != create_inspection_id("12345678", date + pd.Timedelta(days=1), "Initial")
