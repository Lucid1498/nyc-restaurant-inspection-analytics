"""Unit tests for raw inspection data quality checks."""

import numpy as np
import pandas as pd

from src.data_validation import (
    validate_identifiers,
    validate_dates,
    validate_scores,
    validate_violations,
)


def test_identifier_format_and_missing_values():
    raw = pd.DataFrame({"camis": [" 12345678 ", "12X45678", None, "87654321"]})
    result = validate_identifiers(raw)
    assert result["valid_camis_format"].tolist() == [True, False, False, True]
    assert result["camis_values"].iloc[0] == "12345678"
    counts = result["identifier_validation"].set_index("Validation check")["Count"]
    assert counts["Missing restaurant identifiers"] == 1
    assert counts["Unexpected identifier format"] == 1


def test_dates_detect_placeholders_invalid_values_and_future_inspections():
    raw = pd.DataFrame({
        "inspection_date": ["2024-01-01", "1900-01-01", "invalid", "2024-03-01"],
        "grade_date": ["2024-01-02", None, None, "2024-03-02"],
        "record_date": ["2024-02-01"] * 4,
    })
    result = validate_dates(raw)
    assert result["valid_inspection_dates"].tolist() == [True, False, False, True]
    assert result["inspection_after_record"].tolist() == [False, False, False, True]
    assert pd.isna(result["parsed_dates"].loc[2, "inspection_date"])
    counts = result["date_consistency_summary"].set_index("Validation check")["Affected records"]
    assert counts["Placeholder inspection dates"] == 1
    assert counts["Inspection date after record date"] == 1


def test_scores_distinguish_invalid_and_unusually_high_values():
    raw = pd.DataFrame({
        "score": [0, -2, "bad", np.inf, 12.5, 110, None],
        "camis": ["12345678"] * 7,
        "inspection_date": ["2024-01-01"] * 7,
        "inspection_type": ["Cycle Inspection / Initial Inspection"] * 7,
        "grade": ["A"] * 7,
        "critical_flag": ["Critical"] * 7,
        "violation_code": ["01A"] * 7,
    })
    counts = validate_scores(raw)["score_validation"].set_index("Validation check")["Affected records"]
    assert counts["Missing original scores"] == 1
    assert counts["Non-numeric scores"] == 1
    assert counts["Non-finite scores"] == 1
    assert counts["Negative scores"] == 1
    assert counts["Fractional scores"] == 1
    assert counts["Scores equal to zero"] == 1


def test_violation_consistency_flags_missing_pairs():
    raw = pd.DataFrame({
        "violation_code": [" 01a ", None, "02B", None],
        "violation_description": ["Documented", "Description only", None, None],
        "critical_flag": [" critical ", "Critical", "Not Critical", None],
    })
    result = validate_violations(raw)
    counts = result["violation_validation"].set_index("Validation check")["Affected records"]
    assert result["violation_codes"].iloc[0] == "01A"
    assert counts["Violation code without description"] == 1
    assert counts["Description without violation code"] == 1
    assert counts["Critical flag without violation code"] == 1
