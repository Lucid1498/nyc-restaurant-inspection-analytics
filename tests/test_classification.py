"""Tests for binary metrics, threshold decisions and classification baselines."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.config import HISTORICAL_CONTEXT_COLUMN
from src.modeling_preparation import build_model_preprocessor
from src.classification import (
    calculate_classification_metrics, apply_classification_threshold,
    predict_positive_probability, fit_and_evaluate_classifier,
    predict_majority_baseline, predict_historical_class_baseline,
    predict_always_unfavorable_baseline, predict_context_classification_baseline,
    summarize_classification_subgroups, exportable_classification_metrics,
)


def test_classification_metrics_against_known_confusion_counts():
    metrics = calculate_classification_metrics([0, 0, 1, 1], [0, 1, 0, 1], [0.1, 0.6, 0.4, 0.9])
    for name in ["Accuracy", "Balanced_Accuracy", "Precision", "Recall", "F1"]:
        np.testing.assert_allclose(metrics[name], .5)
    np.testing.assert_allclose(metrics["ROC_AUC"], .75)
    np.testing.assert_allclose(metrics["Brier_Score"], .185)


def test_single_class_auc_is_unavailable_and_serializes_to_none():
    metrics = calculate_classification_metrics([1, 1], [1, 1], [.8, .9])
    assert np.isnan(metrics["ROC_AUC"])
    assert np.isnan(metrics["Average_Precision"])
    exported = exportable_classification_metrics(metrics, list(metrics))
    assert exported["ROC_AUC"] is None
    assert exported["Average_Precision"] is None
    assert exported["Recall"] == 1.0


def test_threshold_includes_exact_boundary_and_respects_custom_threshold():
    probabilities = [.249, .25, .499, .5, 1.]
    np.testing.assert_array_equal(apply_classification_threshold(probabilities, .25), [0, 1, 1, 1, 1])
    np.testing.assert_array_equal(apply_classification_threshold(probabilities), [0, 0, 0, 1, 1])


def test_positive_probability_uses_class_label_not_column_position():
    class ReversedClassOrder:
        classes_ = np.array([1, 0])
        def predict_proba(self, features):
            return np.array([[.8, .2], [.1, .9]])
    np.testing.assert_array_equal(predict_positive_probability(ReversedClassOrder(), None), [.8, .1])


def test_majority_and_always_unfavorable_reference_baselines():
    X = pd.DataFrame({"x": [1, 2, 3]})
    predictions, probabilities = predict_majority_baseline(X, .4)
    np.testing.assert_array_equal(predictions, [0, 0, 0])
    np.testing.assert_allclose(probabilities, [.4, .4, .4])
    predictions, probabilities = predict_always_unfavorable_baseline(X)
    np.testing.assert_array_equal(predictions, [1, 1, 1])
    np.testing.assert_allclose(probabilities, [1., 1., 1.])


def test_historical_class_baseline_uses_score_boundary_and_missing_fallback():
    X = pd.DataFrame({"historical_latest_score": [13., 14., 30., np.nan]})
    predictions, scores = predict_historical_class_baseline(X, .6)
    np.testing.assert_array_equal(predictions, [0, 1, 1, 1])
    np.testing.assert_allclose(scores, [0., 1., 1., .6])


def test_context_classification_baseline_handles_unseen_and_missing_context():
    X = pd.DataFrame({HISTORICAL_CONTEXT_COLUMN: ["Initial", "Reinspection", "Unknown", None]})
    predictions, scores = predict_context_classification_baseline(X, {"Initial": .7, "Reinspection": .2}, .4)
    np.testing.assert_array_equal(predictions, [1, 0, 0, 0])
    np.testing.assert_allclose(scores, [.7, .2, .4, .4])


def test_classifier_evaluation_uses_requested_threshold_and_clones_estimator():
    X_train = pd.DataFrame({"score": [1., 2., 3., 10., 11., 12.]})
    y_train = np.array([0, 0, 0, 1, 1, 1])
    X_eval = pd.DataFrame({"score": [2., 6., 11.]})
    y_eval = np.array([0, 1, 1])
    linear = build_model_preprocessor(["score"], [], scale_numeric=True)
    tree = build_model_preprocessor(["score"], [])
    estimator = LogisticRegression()
    fitted, probabilities, metrics = fit_and_evaluate_classifier(
        "Synthetic logistic", estimator, "linear", X_train, y_train, X_eval, y_eval,
        threshold=.25, linear_preprocessor=linear, tree_preprocessor=tree,
    )
    np.testing.assert_allclose(probabilities, predict_positive_probability(fitted, X_eval))
    assert np.all((probabilities >= 0) & (probabilities <= 1))
    expected = calculate_classification_metrics(y_eval, apply_classification_threshold(probabilities, .25), probabilities)
    for metric, value in expected.items():
        np.testing.assert_allclose(metrics[metric], value)
    assert metrics["threshold"] == .25
    assert not hasattr(estimator, "coef_")
    assert not hasattr(linear, "transformers_")


def test_classification_subgroups_reconcile_observation_and_error_counts():
    predictions = pd.DataFrame({
        "group_label": ["A"] * 4,
        "actual_class": [0, 0, 1, 1], "predicted_class": [0, 1, 0, 1],
        "unfavorable_probability_or_score": [.1, .8, .2, .9],
        "classification_error_type": ["True negative", "False positive", "False negative", "True positive"],
    })
    result = summarize_classification_subgroups(predictions, "group_label").iloc[0]
    assert result["observations"] == 4
    assert result["false_positive_count"] == 1
    assert result["false_negative_count"] == 1
    assert result["actual_unfavorable_count"] == 2
