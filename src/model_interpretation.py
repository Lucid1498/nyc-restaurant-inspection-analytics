"""Retrospective model interpretation and consolidated reporting helpers.

The fitted pipelines are never retrained or tuned here. Individual permutation
importance uses the original predictor columns; group permutations preserve
within-group relationships. Scores are task-specific, not causal effects.
"""
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, f1_score

from src.config import RANDOM_STATE, PERMUTATION_REPEATS
from src.feature_engineering import feature_group_lookup
from src.regression import constrain_regression_predictions
from src.classification import predict_positive_probability, apply_classification_threshold


def regression_interpretation_scorer(
    estimator,
    X,
    y
):
    predictions = constrain_regression_predictions(
        estimator.predict(X)
    )

    return -mean_absolute_error(
        y,
        predictions
    )


def classification_interpretation_scorer(
    estimator,
    X,
    y,
    *,
    decision_threshold
):
    probabilities = predict_positive_probability(
        estimator,
        X
    )

    predictions = apply_classification_threshold(
        probabilities,
        decision_threshold
    )

    return f1_score(
        y,
        predictions,
        zero_division=0
    )


def calculate_feature_permutation_importance(
    model,
    features,
    target,
    scorer,
    task,
    model_name
):
    """Calculate importance for original predictor columns."""

    start_time = perf_counter()

    importance = permutation_importance(
        estimator=model,
        X=features,
        y=target,
        scoring=scorer,
        n_repeats=PERMUTATION_REPEATS,
        random_state=RANDOM_STATE,
        n_jobs=1
    )

    summary = pd.DataFrame({
        "feature": features.columns,

        "importance_mean":
            importance.importances_mean,

        "importance_std":
            importance.importances_std,

        "importance_min":
            importance.importances.min(axis=1),

        "importance_max":
            importance.importances.max(axis=1)
    })

    summary["feature_group"] = (
        summary["feature"]
        .map(feature_group_lookup)
    )

    summary["task"] = task
    summary["model"] = model_name

    summary = (
        summary
        .sort_values(
            ["importance_mean", "feature"],
            ascending=[False, True]
        )
        .reset_index(drop=True)
    )

    summary["importance_rank"] = np.arange(
        1,
        len(summary) + 1
    )

    elapsed = perf_counter() - start_time

    print(
        f"{task} permutation importance completed "
        f"in {elapsed:.2f} seconds."
    )

    return summary


def calculate_group_permutation_importance(
    model,
    features,
    target,
    scorer,
    groups,
    task,
    model_name
):
    """Measure joint importance of historical feature groups."""

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    reference_score = scorer(
        model,
        features,
        target
    )

    records = []

    for group_name, columns in groups.items():

        importance_values = []

        for repeat in range(PERMUTATION_REPEATS):

            shuffled_features = features.copy()

            permutation_indices = (
                rng.permutation(
                    len(features)
                )
            )

            # Apply the same permutation to every group member
            for column in columns:

                shuffled_features[column] = (
                    features[column]
                    .iloc[permutation_indices]
                    .to_numpy()
                )

            shuffled_score = scorer(
                model,
                shuffled_features,
                target
            )

            importance_values.append(
                reference_score - shuffled_score
            )

        records.append({
            "task": task,

            "model": model_name,

            "feature_group": group_name,

            "feature_count": len(columns),

            "importance_mean":
                np.mean(importance_values),

            "importance_std":
                np.std(importance_values),

            "importance_min":
                np.min(importance_values),

            "importance_max":
                np.max(importance_values)
        })

    return (
        pd.DataFrame(records)
        .sort_values(
            "importance_mean",
            ascending=False
        )
        .reset_index(drop=True)
    )


def extract_native_model_importance(
    pipeline,
    task,
    model_name
):
    """Extract model-specific interpretation where supported."""

    estimator = pipeline.named_steps["model"]

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    transformed_names = (
        preprocessor.get_feature_names_out()
    )

    output_columns = [
        "task",
        "model",
        "transformed_feature",
        "interpretation_type",
        "native_value",
        "absolute_value",
        "native_rank"
    ]

    # Linear coefficients
    if hasattr(estimator, "coef_"):

        native_values = np.asarray(
            estimator.coef_
        ).reshape(-1)

        interpretation_type = (
            "Log-odds coefficient"
            if task == "Classification"
            else "Regression coefficient"
        )

    # Tree impurity-based importance
    elif hasattr(
        estimator,
        "feature_importances_"
    ):

        native_values = np.asarray(
            estimator.feature_importances_
        )

        interpretation_type = (
            "Impurity-based importance"
        )

    else:

        print(
            f"{model_name}: native importance unavailable. "
            "Use permutation importance."
        )

        return pd.DataFrame(
            columns=output_columns
        )

    assert len(native_values) == len(
        transformed_names
    )

    summary = pd.DataFrame({
        "task": task,

        "model": model_name,

        "transformed_feature":
            transformed_names,

        "interpretation_type":
            interpretation_type,

        "native_value":
            native_values,

        "absolute_value":
            np.abs(native_values)
    })

    summary = (
        summary
        .sort_values(
            "absolute_value",
            ascending=False
        )
        .reset_index(drop=True)
    )

    summary["native_rank"] = np.arange(
        1,
        len(summary) + 1
    )

    return summary[output_columns]


def leading_positive_importance(
    summary,
    label_column
):
    positive_rows = summary.loc[
        summary["importance_mean"].gt(0)
    ]

    if positive_rows.empty:
        return "No positive importance observed"

    return positive_rows.loc[
        positive_rows[
            "importance_mean"
        ].idxmax(),
        label_column
    ]


def format_project_metric(
    value,
    decimals=3
):
    """Format available numerical findings consistently."""

    if pd.isna(value) or not np.isfinite(value):
        return "Not available"

    return f"{value:,.{decimals}f}"


def describe_baseline_comparison(
    difference
):
    """Describe performance relative to a reference baseline."""

    if pd.isna(difference):
        return "could not be compared with"

    if np.isclose(difference, 0):
        return "matched"

    if difference > 0:
        return "outperformed"

    return "underperformed"
