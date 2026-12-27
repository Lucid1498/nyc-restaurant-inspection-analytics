"""Tests for chronological history and next-inspection target construction."""

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src import feature_engineering as fe


def synthetic_events():
    """Two fictional establishments, including a multi-event inspection day."""
    rows = []
    for camis, date, kind, score, count in [
        ("12345678", "2024-01-01", "Initial", 10, 1),
        ("12345678", "2024-02-01", "Initial", 20, 1),
        ("12345678", "2024-03-01", "Initial", 30, 1),
        ("12345678", "2024-03-01", "Re-inspection", 40, 1),
        ("87654321", "2024-01-15", "Initial", 50, 0),
        ("87654321", "2024-02-15", "Initial", 8, 1),
    ]:
        rows.append({
            "camis": camis, "inspection_date": pd.Timestamp(date),
            "inspection_type": f"Cycle Inspection / {kind} Inspection" if kind == "Initial"
                else "Cycle Inspection / Re-inspection",
            "inspection_id": f"event-{len(rows)}",
            "score": float(score), "has_score": True, "grade": "A",
            "violation_record_count": count, "critical_violation_count": count,
            "noncritical_violation_count": 0, "unknown_criticality_count": 0,
            "has_critical_violation": bool(count), "has_documented_violation": bool(count),
            "boro": "Brooklyn", "cuisine_description": "Synthetic cuisine",
        })
    return pd.DataFrame(rows)


def synthetic_violations():
    return pd.DataFrame({
        "camis": ["12345678"] * 4 + ["87654321"],
        "inspection_date": pd.to_datetime([
            "2024-01-01", "2024-02-01", "2024-03-01", "2024-03-01", "2024-02-15"
        ]),
        "violation_code": ["01A", "01A", "02B", "03C", "01A"],
    })


def historical_features(events=None, violations=None):
    events = synthetic_events() if events is None else events
    violations = synthetic_violations() if violations is None else violations
    history = fe.build_activity_features(fe.build_inspection_days(events))
    history = fe.add_score_features(history)
    history = fe.add_recent_score_features(history)
    history = fe.add_violation_features(history)
    history = fe.add_recent_violation_features(history)
    history = fe.add_recurrence_features(history, violations)
    return fe.add_context_features(history)


def test_same_day_events_preserve_counts_but_invalidate_target():
    events = synthetic_events()
    days = fe.build_inspection_days(events)
    multi = days.loc[days["multiple_daily_events"]].iloc[0]
    assert len(days) == 5
    assert days["daily_inspection_count"].sum() == len(events)
    assert multi["daily_inspection_count"] == 2
    assert multi["daily_mean_score"] == 35
    assert pd.isna(multi["single_event_score"])
    assert pd.isna(multi["single_event_id"])
    assert pd.isna(multi["single_event_grade"])


def test_historical_features_are_cumulative_and_restaurant_specific():
    history = historical_features()
    a = history.loc[history["camis"].eq("12345678")]
    b = history.loc[history["camis"].eq("87654321")]
    assert a["historical_inspection_count"].tolist() == [1, 2, 4]
    np.testing.assert_allclose(a["historical_mean_score"], [10, 15, 65 / 3])
    assert b["historical_inspection_count"].tolist() == [1, 2]
    assert b["historical_mean_score"].iloc[0] == 50
    assert a["historical_total_violations"].tolist() == [1, 2, 4]


def test_violation_recurrence_counts_distinct_reference_dates():
    history = historical_features()
    a = history.loc[history["camis"].eq("12345678")]
    b = history.loc[history["camis"].eq("87654321")]
    assert a["historical_unique_violation_codes"].tolist() == [1, 1, 3]
    assert a["historical_recurring_violation_codes"].tolist() == [0, 1, 1]
    assert a["latest_day_repeated_violation_codes"].tolist() == [0, 1, 0]
    assert b["historical_recurring_violation_codes"].tolist() == [0, 0]


def test_future_record_changes_cannot_change_earlier_predictors():
    events = synthetic_events()
    violations = synthetic_violations()
    baseline = historical_features(events.copy(), violations.copy())
    future = pd.Timestamp("2024-03-01")
    events.loc[events["inspection_date"].eq(future), "score"] = 1000
    violations.loc[violations["inspection_date"].eq(future), "violation_code"] = "NEW"
    altered = historical_features(events, violations)
    columns = ["camis", "reference_date", *fe.FEATURE_COLUMNS]
    assert_frame_equal(
        baseline.loc[baseline["reference_date"].lt(future), columns].reset_index(drop=True),
        altered.loc[altered["reference_date"].lt(future), columns].reset_index(drop=True),
    )


def test_prediction_candidates_use_next_date_and_exclude_future_predictors():
    _, candidates = fe.build_prediction_candidates(historical_features())
    assert len(candidates) == 3
    assert (candidates["target_inspection_date"] > candidates["reference_date"]).all()
    a = candidates.loc[candidates["camis"].eq("12345678")]
    assert a.iloc[0]["target_score"] == 20
    assert a.iloc[1]["target_daily_inspection_count"] == 2
    assert pd.isna(a.iloc[1]["target_inspection_id"])
    assert set(fe.FEATURE_COLUMNS).isdisjoint(fe.TARGET_AUDIT_COLUMNS)
