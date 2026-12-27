"""Unit tests for regression metrics, baselines and shared preprocessing."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.config import HISTORICAL_CONTEXT_COLUMN
from src.modeling_preparation import build_model_preprocessor, matrix_contains_only_finite_values
from src.regression import (
    calculate_regression_metrics, constrain_regression_predictions,
    predict_historical_score, fit_historical_context_baseline,
    predict_historical_context, add_prediction_timing_groups,
    summarize_regression_subgroups, fit_and_evaluate_regressor,
)


def test_regression_metrics_against_hand_calculation():
    result = calculate_regression_metrics([10, 20, 30], [8, 23, 30])
    np.testing.assert_allclose(result["MAE"], 5 / 3)
    np.testing.assert_allclose(result["RMSE"], np.sqrt(13 / 3))
    np.testing.assert_allclose(result["R2"], 1 - 13 / 200)


def test_regression_predictions_are_constrained_to_nonnegative_scores():
    np.testing.assert_array_equal(constrain_regression_predictions([-5, 0, 12.5]), [0, 0, 12.5])


def test_historical_score_baseline_uses_fallback_and_clamps_negative_values():
    features = pd.DataFrame({"historical_latest_score": [12.0, np.nan, -4.0]})
    np.testing.assert_array_equal(predict_historical_score(features, 18), [12, 18, 0])


def test_historical_context_baseline_uses_only_supplied_development_targets():
    development = pd.DataFrame({HISTORICAL_CONTEXT_COLUMN: ["Initial", "Initial", "Reinspection", None]})
    statistics = fit_historical_context_baseline(development, [10, 30, 12, 90])
    assert statistics == {"Initial": 20.0, "Reinspection": 12.0}
    evaluation = pd.DataFrame({HISTORICAL_CONTEXT_COLUMN: ["Reinspection", "Unknown", None, "Initial"]})
    np.testing.assert_array_equal(predict_historical_context(evaluation, statistics, 15), [12, 15, 15, 20])


def test_prediction_timing_age_boundaries():
    ages = [0, 1, 90, 91, 180, 181, 365, 366]
    data = pd.DataFrame({"history_age_days": ages, "is_carried_forward": np.array(ages) > 0})
    result = add_prediction_timing_groups(data)
    assert result["history_age_group"].tolist() == [
        "0 days", "1-90 days", "1-90 days", "91-180 days",
        "91-180 days", "181-365 days", "181-365 days", "366+ days",
    ]
    assert result["prediction_timing_group"].iloc[0] == "Reference-date prediction"
    assert result["prediction_timing_group"].iloc[1:].eq("Carried-forward history").all()
    assert "history_age_group" not in data.columns


def test_shared_preprocessor_uses_training_median_and_handles_unseen_categories():
    X_train = pd.DataFrame({"score": [2., 4., np.nan, 8.], "context": ["A", "B", np.nan, "A"]})
    X_eval = pd.DataFrame({"score": [np.nan, 999.], "context": ["UNSEEN", "A"]})
    transformer = build_model_preprocessor(["score"], ["context"], scale_numeric=False)
    transformer.fit(X_train)
    result = transformer.transform(X_eval)
    assert matrix_contains_only_finite_values(result)
    assert result.shape[0] == 2
    imputer = transformer.named_transformers_["numeric"].named_steps["imputer"]
    np.testing.assert_allclose(imputer.statistics_, [4.])
    encoded = result.toarray() if hasattr(result, "toarray") else result
    names = transformer.get_feature_names_out()
    score_index = list(names).index("numeric__score")
    assert encoded[0, score_index] == 4
    categorical = [i for i, name in enumerate(names) if name.startswith("categorical__")]
    assert encoded[0, categorical].sum() == 0
    assert not matrix_contains_only_finite_values(np.array([[1., np.inf]]))


def test_regression_fit_evaluation_clones_pipeline_and_matches_metrics():
    X_train = pd.DataFrame({"score": [1., 2., 3., 4.]})
    X_eval = pd.DataFrame({"score": [-1., 6.]})
    y_train = np.array([2., 4., 6., 8.])
    y_eval = np.array([0., 12.])
    linear = build_model_preprocessor(["score"], [], scale_numeric=True)
    tree = build_model_preprocessor(["score"], [])
    estimator = LinearRegression()
    pipeline, predictions, result = fit_and_evaluate_regressor(
        "Synthetic linear", estimator, "linear", X_train, y_train, X_eval, y_eval,
        linear_preprocessor=linear, tree_preprocessor=tree,
    )
    np.testing.assert_allclose(predictions, [0, 12], atol=1e-10)
    assert result["MAE"] < 1e-10
    assert result["model"] == "Synthetic linear"
    assert result["fit_seconds"] >= 0
    assert pipeline.named_steps["model"] is not estimator
    assert not hasattr(estimator, "coef_")
    assert not hasattr(linear, "transformers_")


def test_regression_subgroup_observations_and_errors_reconcile():
    actual = np.array([10., 20., 30.])
    predicted = np.array([12., 19., 26.])
    residual = actual - predicted
    data = pd.DataFrame({
        "group_label": ["A", "A", "B"], "actual_score": actual, "predicted_score": predicted,
        "absolute_error": abs(residual), "residual": residual,
    })
    result = summarize_regression_subgroups(data, "group_label").set_index("group")
    assert result["observations"].sum() == 3
    np.testing.assert_allclose(result.loc["A", "MAE"], 1.5)
    np.testing.assert_allclose(result.loc["B", "RMSE"], 4)
