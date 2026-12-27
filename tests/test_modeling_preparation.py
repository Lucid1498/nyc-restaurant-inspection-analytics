"""Tests for target eligibility, temporal partitions and feature screening."""

import numpy as np
import pandas as pd

from src.config import PREDICTION_METADATA_COLUMNS
from src.feature_engineering import FEATURE_COLUMNS, NUMERIC_FEATURE_COLUMNS, CATEGORICAL_FEATURE_COLUMNS
from src.modeling_preparation import (
    build_eligible_population,
    construct_predictive_targets,
    create_fixed_cutoff_partitions,
    extract_model_features,
    profile_training_features,
    select_training_features,
)


def test_target_eligibility_reconciles_each_exclusion_reason():
    n = 7
    candidates = pd.DataFrame({
        "camis": ["12345678"] * n,
        "reference_date": pd.to_datetime(["2024-01-01"] * n),
        "target_inspection_date": pd.to_datetime(["2024-02-01"] * n),
        "target_daily_inspection_count": [1] * n,
        "target_inspection_id": [f"target-{i}" for i in range(n)],
        "target_inspection_type": ["Cycle Inspection / Initial Inspection"] * n,
        "target_score": [12.0] * n,
    })
    candidates.loc[1, "target_inspection_date"] = pd.Timestamp("2024-01-01")
    candidates.loc[2, "target_daily_inspection_count"] = 2
    candidates.loc[3, "target_inspection_id"] = None
    candidates.loc[4, "target_inspection_type"] = "Other context"
    candidates.loc[5, "target_score"] = np.nan
    candidates.loc[6, "target_score"] = -1
    eligible, excluded, audit = build_eligible_population(candidates)
    assert eligible["target_inspection_id"].tolist() == ["target-0"]
    assert len(excluded) == 6
    assert excluded["target_exclusion_reason"].nunique() == 6
    assert audit["excluded_candidates"].tolist() == [1] * 6


def test_target_score_boundaries_define_binary_and_severity_labels():
    dataset = pd.DataFrame({
        "target_score": [0, 13, 14, 27, 28, 105],
        "target_inspection_date": pd.to_datetime(["2024-01-01"] * 6),
    })
    result = construct_predictive_targets(dataset)
    assert result["target_unfavorable"].tolist() == [0, 0, 1, 1, 1, 1]
    assert result["target_score_severity"].tolist() == [
        "A-range score", "A-range score", "B-range score",
        "B-range score", "C-range score", "C-range score",
    ]
    assert result["target_year"].tolist() == [2024] * 6


def cutoff_dataset():
    return pd.DataFrame({
        "target_inspection_id": list("ABCDEFG"),
        "reference_date": pd.to_datetime([
            "2024-01-01", "2024-01-01", "2024-01-01", "2024-02-05",
            "2024-02-10", "2024-02-10", "2024-03-05",
        ]),
        "target_inspection_date": pd.to_datetime([
            "2024-01-20", "2024-02-01", "2024-02-10", "2024-02-20",
            "2024-03-01", "2024-03-10", "2024-03-20",
        ]),
    })


def test_fixed_cutoff_excludes_boundary_outcomes_and_reconciles_population():
    data = cutoff_dataset()
    partitions, excluded = create_fixed_cutoff_partitions(data, "2024-02-01", "2024-03-01")
    assert partitions["Training"]["target_inspection_id"].tolist() == ["A"]
    assert partitions["Validation"]["target_inspection_id"].tolist() == ["C", "D"]
    assert partitions["Test"]["target_inspection_id"].tolist() == ["F", "G"]
    assert set(excluded["target_inspection_id"]) == {"B", "E"}
    assert sum(len(p) for p in partitions.values()) + len(excluded) == len(data)
    for part in partitions.values():
        assert (part["reference_date"] <= part["prediction_date"]).all()
        assert (part["prediction_date"] < part["target_inspection_date"]).all()


def test_fixed_cutoff_carries_history_forward_without_changing_reference_date():
    parts, _ = create_fixed_cutoff_partitions(cutoff_dataset(), "2024-02-01", "2024-03-01")
    validation = parts["Validation"].set_index("target_inspection_id")
    test = parts["Test"].set_index("target_inspection_id")
    assert validation.loc["C", "reference_date"] == pd.Timestamp("2024-01-01")
    assert validation.loc["C", "prediction_date"] == pd.Timestamp("2024-02-01")
    assert validation.loc["C", "history_age_days"] == 31
    assert validation.loc["C", "forecast_horizon_days"] == 9
    assert bool(validation.loc["C", "is_carried_forward"])
    assert not bool(validation.loc["D", "is_carried_forward"])
    assert test.loc["F", "prediction_date"] == pd.Timestamp("2024-03-01")
    assert test.loc["F", "history_age_days"] == 20
    assert test.loc["F", "forecast_horizon_days"] == 9
    assert not bool(test.loc["G", "is_carried_forward"])


def test_predictor_allowlist_excludes_targets_identifiers_and_timing_metadata():
    data = pd.DataFrame({
        col: ["a", "b", None] if col in CATEGORICAL_FEATURE_COLUMNS else [1, 2, 3]
        for col in FEATURE_COLUMNS
    })
    data["camis"] = "12345678"
    data["target_score"] = 99
    data["target_unfavorable"] = 1
    for column in PREDICTION_METADATA_COLUMNS:
        data[column] = 0
    features = extract_model_features(data)
    assert features.columns.tolist() == FEATURE_COLUMNS
    assert set(features.columns).isdisjoint(["camis", "target_score", "target_unfavorable", *PREDICTION_METADATA_COLUMNS])
    assert all(features[col].dtype == np.dtype("float64") for col in NUMERIC_FEATURE_COLUMNS)


def test_training_feature_screening_excludes_constant_and_all_missing_only():
    data = pd.DataFrame({
        col: ["a", "b", "c"] if col in CATEGORICAL_FEATURE_COLUMNS else [1.0, 2.0, 3.0]
        for col in FEATURE_COLUMNS
    })
    missing, constant, partially_missing = NUMERIC_FEATURE_COLUMNS[:3]
    data[missing] = np.nan
    data[constant] = 1.0
    data[partially_missing] = [1.0, np.nan, 1.0]
    profile = profile_training_features(extract_model_features(data))
    _, excluded, active, numeric, categorical = select_training_features(profile)
    assert set(excluded) == {missing, constant}
    assert partially_missing in active
    assert set(active) == set(numeric) | set(categorical)
