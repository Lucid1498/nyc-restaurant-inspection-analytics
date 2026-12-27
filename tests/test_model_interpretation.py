"""Verify interpretation scoring, deterministic permutations and reporting."""
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from sklearn.linear_model import LinearRegression

from src.modeling_preparation import build_model_preprocessor
from src.regression import build_regression_pipeline
from src.model_interpretation import (
    regression_interpretation_scorer, classification_interpretation_scorer,
    calculate_feature_permutation_importance, calculate_group_permutation_importance,
    extract_native_model_importance, leading_positive_importance,
    format_project_metric, describe_baseline_comparison,
)


def fitted_synthetic_pipeline():
    X = pd.DataFrame({
        "historical_latest_score": np.arange(1., 21.),
        "historical_inspection_count": np.ones(20),
    })
    y = 3 * X["historical_latest_score"]
    preprocessor = build_model_preprocessor(list(X.columns), [])
    pipeline = build_regression_pipeline(
        LinearRegression(), "tree",
        linear_preprocessor=preprocessor, tree_preprocessor=preprocessor,
    )
    return pipeline.fit(X, y), X, y


def test_regression_interpretation_uses_clipped_predictions_and_negative_mae():
    class FakeModel:
        def predict(self, X):
            return [-4., 15.]
    assert regression_interpretation_scorer(FakeModel(), None, [0, 10]) == -2.5


def test_classification_interpretation_uses_selected_threshold():
    class FakeModel:
        classes_ = np.array([0, 1])
        def predict_proba(self, X):
            return np.array([[.9, .1], [.7, .3], [.3, .7]])
    assert classification_interpretation_scorer(FakeModel(), None, [0, 1, 1], decision_threshold=.25) == 1.
    assert classification_interpretation_scorer(FakeModel(), None, [0, 1, 1], decision_threshold=.5) < 1.


def test_permutation_importance_is_reproducible_and_ranks_signal_first():
    model, X, y = fitted_synthetic_pipeline()
    original = X.copy(deep=True)
    args = (model, X, y, regression_interpretation_scorer, "Regression", "Synthetic")
    first = calculate_feature_permutation_importance(*args)
    second = calculate_feature_permutation_importance(*args)
    assert_frame_equal(first, second)
    assert_frame_equal(X, original)
    assert first["feature"].iloc[0] == "historical_latest_score"
    assert first["importance_mean"].iloc[0] > 0
    assert abs(first["importance_mean"].iloc[1]) < 1e-10
    assert first["importance_rank"].tolist() == [1, 2]
    assert first["feature_group"].notna().all()


def test_group_permutation_preserves_within_group_alignment():
    X = pd.DataFrame({"a": np.arange(20), "b": np.arange(20) * 2})
    original = X.copy(deep=True)
    y = X["a"].copy()

    def scorer(estimator, features, target):
        np.testing.assert_array_equal(features["b"], 2 * features["a"])
        return -np.abs(features["a"].to_numpy() - target.to_numpy()).mean()

    result = calculate_group_permutation_importance(
        None, X, y, scorer, {"linked": ["a", "b"]}, "Regression", "Synthetic",
    )
    assert result["feature_count"].iloc[0] == 2
    assert result["importance_mean"].iloc[0] > 0
    assert_frame_equal(X, original)


def test_native_importance_matches_transformed_feature_names_and_coefficients():
    model, _, _ = fitted_synthetic_pipeline()
    summary = extract_native_model_importance(model, "Regression", "Synthetic")
    assert set(summary["transformed_feature"]) == set(model.named_steps["preprocessor"].get_feature_names_out())
    assert summary["native_rank"].tolist() == [1, 2]
    assert summary.iloc[0]["transformed_feature"] == "numeric__historical_latest_score"
    np.testing.assert_allclose(summary.iloc[0]["native_value"], 3.)
    assert summary["absolute_value"].is_monotonic_decreasing


def test_interpretation_reporting_handles_missing_and_nonpositive_importance():
    summary = pd.DataFrame({"feature": ["a", "b"], "importance_mean": [-1., 0.]})
    assert leading_positive_importance(summary, "feature") == "No positive importance observed"
    summary.loc[1, "importance_mean"] = .2
    assert leading_positive_importance(summary, "feature") == "b"
    assert format_project_metric(np.nan) == "Not available"
    assert format_project_metric(np.inf) == "Not available"
    assert format_project_metric(1.23456, 2) == "1.23"
    assert describe_baseline_comparison(.2) == "outperformed"
    assert describe_baseline_comparison(-.2) == "underperformed"
    assert describe_baseline_comparison(0) == "matched"
