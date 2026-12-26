"""Binary classification for subsequent eligible restaurant inspections.

Learned models and thresholds are selected on validation F1, then evaluated
on the reserved chronological test population after development refitting.
"""
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score, brier_score_loss
)

from src.config import UNFAVORABLE_SCORE_THRESHOLD, RANDOM_STATE, MODEL_N_JOBS
from src.regression import predict_historical_context



def calculate_classification_metrics(
    y_true,
    y_pred,
    probabilities
):
    """Calculate classification and probability metrics."""

    both_classes_present = (
        len(np.unique(y_true)) == 2
    )

    return {
        "Accuracy": accuracy_score(
            y_true, y_pred
        ),

        "Balanced_Accuracy": balanced_accuracy_score(
            y_true, y_pred
        ),

        "Precision": precision_score(
            y_true, y_pred,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true, y_pred,
            zero_division=0
        ),

        "F1": f1_score(
            y_true, y_pred,
            zero_division=0
        ),

        "ROC_AUC": (
            roc_auc_score(
                y_true, probabilities
            )
            if both_classes_present
            else np.nan
        ),

        "Average_Precision": (
            average_precision_score(
                y_true, probabilities
            )
            if both_classes_present
            else np.nan
        ),

        "Brier_Score": brier_score_loss(
            y_true, probabilities
        )
    }


def apply_classification_threshold(
    probabilities,
    threshold=0.50
):
    """Convert positive-class probabilities into predictions."""

    return (
        np.asarray(probabilities) >= threshold
    ).astype("int8")


def build_classification_pipeline(
    estimator,
    preprocessing_type="tree",
    *,
    linear_preprocessor,
    tree_preprocessor
):
    """Construct an independent classification pipeline."""

    if preprocessing_type == "linear":

        preprocessor = clone(
            linear_preprocessor
        )

    elif preprocessing_type in {
        "tree",
        "dense_tree"
    }:

        preprocessor = clone(
            tree_preprocessor
        )

        if preprocessing_type == "dense_tree":

            preprocessor.set_params(
                sparse_threshold=0.0
            )

    else:

        raise ValueError(
            f"Unsupported preprocessing: "
            f"{preprocessing_type}"
        )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", clone(estimator))
    ])


def predict_positive_probability(
    pipeline,
    features
):
    """Extract probabilities associated with positive class 1."""

    positive_class_index = np.flatnonzero(
        pipeline.classes_ == 1
    )

    assert len(positive_class_index) == 1

    probabilities = pipeline.predict_proba(
        features
    )[:, positive_class_index[0]]

    return probabilities


def fit_and_evaluate_classifier(
    model_name,
    estimator,
    preprocessing_type,
    X_fit,
    y_fit,
    X_eval,
    y_eval,
    threshold=0.50,
    *,
    linear_preprocessor,
    tree_preprocessor
):
    """Fit and evaluate an independent classifier."""

    pipeline = build_classification_pipeline(
        estimator,
        preprocessing_type,
        linear_preprocessor=linear_preprocessor,
        tree_preprocessor=tree_preprocessor
    )

    start_time = perf_counter()

    pipeline.fit(
        X_fit,
        y_fit
    )

    fit_seconds = (
        perf_counter() - start_time
    )

    probabilities = predict_positive_probability(
        pipeline,
        X_eval
    )

    predictions = apply_classification_threshold(
        probabilities,
        threshold
    )

    metrics = calculate_classification_metrics(
        y_eval,
        predictions,
        probabilities
    )

    result = {
        "model": model_name,
        **metrics,
        "threshold": threshold,
        "fit_seconds": fit_seconds
    }

    return pipeline, probabilities, result


def predict_majority_baseline(
    features,
    positive_prevalence
):
    """Generate majority-class baseline predictions."""

    probabilities = np.full(
        len(features),
        positive_prevalence
    )

    predictions = apply_classification_threshold(
        probabilities,
        0.50
    )

    return predictions, probabilities


def predict_historical_class_baseline(
    features,
    positive_prevalence
):
    """Classify using the latest historical score."""

    scores = features[
        "historical_latest_score"
    ]

    probabilities = np.where(

        scores.notna(),

        scores.ge(
            UNFAVORABLE_SCORE_THRESHOLD
        ).astype(float),

        positive_prevalence
    )

    predictions = apply_classification_threshold(
        probabilities,
        0.50
    )

    return predictions, probabilities


def predict_always_unfavorable_baseline(
    features
):
    """Classify every observation as unfavorable."""

    scores = np.ones(
        len(features),
        dtype=float
    )

    predictions = apply_classification_threshold(
        scores,
        0.50
    )

    return predictions, scores


def predict_context_classification_baseline(
    features,
    context_prevalences,
    fallback_prevalence
):
    """Predict using historical inspection-type prevalence."""

    probabilities = predict_historical_context(
        features,
        context_prevalences,
        fallback_prevalence
    )

    probabilities = np.clip(
        probabilities,
        0,
        1
    )

    predictions = apply_classification_threshold(
        probabilities,
        0.50
    )

    return predictions, probabilities


def summarize_classification_subgroups(
    dataset,
    group_column
):
    """Evaluate classification performance across subgroups."""

    records = []

    for group_name, group in dataset.groupby(

        group_column,

        observed=True,

        dropna=False
    ):

        metrics = calculate_classification_metrics(

            group["actual_class"],

            group["predicted_class"],

            group[
                "unfavorable_probability_or_score"
            ]
        )

        records.append({

            "group":
                str(group_name),

            "observations":
                len(group),

            "actual_unfavorable_count":
                group["actual_class"].sum(),

            "actual_unfavorable_rate":
                group["actual_class"].mean(),

            "predicted_unfavorable_rate":
                group["predicted_class"].mean(),

            "false_positive_count": (
                group[
                    "classification_error_type"
                ].eq("False positive").sum()
            ),

            "false_negative_count": (
                group[
                    "classification_error_type"
                ].eq("False negative").sum()
            ),

            "Accuracy":
                metrics["Accuracy"],

            "Balanced_Accuracy": (
                metrics["Balanced_Accuracy"]

                if group["actual_class"].nunique() == 2

                else np.nan
            ),

            "Precision":
                metrics["Precision"],

            "Recall": (

                metrics["Recall"]

                if group["actual_class"].eq(1).any()

                else np.nan
            ),

            "F1":
                metrics["F1"],

            "ROC_AUC":
                metrics["ROC_AUC"],

            "Average_Precision":
                metrics["Average_Precision"],

            "Brier_Score":
                metrics["Brier_Score"]
        })

    return pd.DataFrame(records)


def exportable_classification_metrics(
    metrics,
    classification_metric_names
):
    """Convert metrics into JSON-compatible values."""

    return {
        metric: (

            float(metrics[metric])

            if pd.notna(metrics[metric])
            and np.isfinite(metrics[metric])

            else None
        )

        for metric in classification_metric_names
    }


def get_classification_model_specs():
    """Return fresh reference classifier configurations."""
    # Define initial classification configurations
    classification_model_specs = {

        "Logistic Regression": {
            "estimator": LogisticRegression(
                C=1.0,
                solver="lbfgs",
                max_iter=2000,
                random_state=RANDOM_STATE
            ),

            "preprocessing": "linear",

            "model_group": "Linear"
        },

        "Decision Tree": {
            "estimator": DecisionTreeClassifier(
                max_depth=8,
                min_samples_leaf=20,
                random_state=RANDOM_STATE
            ),

            "preprocessing": "tree",

            "model_group": "Decision Tree"
        },

        "Random Forest": {
            "estimator": RandomForestClassifier(
                n_estimators=100,
                max_depth=12,
                min_samples_leaf=5,
                max_features=0.7,
                random_state=RANDOM_STATE,
                n_jobs=MODEL_N_JOBS
            ),

            "preprocessing": "tree",

            "model_group": "Tree Ensemble"
        },

        "Histogram Gradient Boosting": {
            "estimator": HistGradientBoostingClassifier(
                max_iter=150,
                learning_rate=0.1,
                max_leaf_nodes=31,
                min_samples_leaf=20,
                l2_regularization=1.0,
                early_stopping=False,
                random_state=RANDOM_STATE
            ),

            "preprocessing": "dense_tree",

            "model_group": "Boosting"
        }
    }

    return classification_model_specs


def get_classification_tuning_grid():
    """Return fresh reference classifier configurations."""
    # Define controlled classification experiments
    classification_tuning_grid = {

        "Logistic Regression": [
            {
                "C": 0.1
            },

            {
                "C": 1.0,
                "class_weight": "balanced"
            }
        ],

        "Decision Tree": [
            {
                "max_depth": 5,
                "min_samples_leaf": 30
            },

            {
                "max_depth": 12,
                "min_samples_leaf": 15
            }
        ],

        "Random Forest": [
            {
                "max_depth": 18,
                "min_samples_leaf": 3
            },

            {
                "max_depth": 10,
                "min_samples_leaf": 10,
                "class_weight": "balanced"
            }
        ],

        "Histogram Gradient Boosting": [
            {
                "max_iter": 250,
                "learning_rate": 0.05,
                "max_leaf_nodes": 15
            },

            {
                "max_iter": 200,
                "max_leaf_nodes": 63,
                "l2_regularization": 5.0
            }
        ]
    }

    return classification_tuning_grid
