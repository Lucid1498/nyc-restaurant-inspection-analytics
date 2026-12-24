"""Regression modeling and shared model-input recovery.

Train on the fixed-cutoff training partition, select on validation MAE, and
evaluate the selected method only after development is complete.
"""
import json
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import (
    PROCESSED_DATA_DIR, SPLIT_RESULTS_DIR, TEMPORAL_SPLIT_METHOD,
    VALIDATION_START_DATE, TEST_START_DATE, REGRESSION_TARGET,
    CLASSIFICATION_TARGET, IDENTIFIER_COLUMNS, OUTCOME_AUDIT_COLUMNS,
    PREDICTION_METADATA_COLUMNS, HISTORICAL_CONTEXT_COLUMN,
    HISTORY_AGE_BINS, HISTORY_AGE_LABELS, MODEL_N_JOBS, RANDOM_STATE
)
from src.checkpoints import load_dataframe_checkpoint
from src.feature_engineering import TARGET_AUDIT_COLUMNS
from src.modeling_preparation import (
    extract_model_features, profile_training_features,
    select_training_features, build_model_preprocessor
)



def load_modeling_inputs():
    """Recover the validated model partitions, schema, and unfitted templates.

    Recompute training-only feature screening to verify the saved configuration.
    The model inputs are never fitted or selected on the evaluation partitions.
    """
    configuration_path = SPLIT_RESULTS_DIR / "modeling_configuration.json"
    with configuration_path.open(encoding="utf-8") as file:
        configuration = json.load(file)

    assert configuration["temporal_split_method"] == TEMPORAL_SPLIT_METHOD
    assert configuration["validation_start_date"] == VALIDATION_START_DATE.isoformat()
    assert configuration["test_start_date"] == TEST_START_DATE.isoformat()
    assert configuration["random_state"] == RANDOM_STATE
    assert configuration["regression_target"] == REGRESSION_TARGET
    assert configuration["classification_target"] == CLASSIFICATION_TARGET

    paths = {
        key: PROCESSED_DATA_DIR / f"{key}_modeling_dataset.parquet"
        for key in ("training", "validation", "test")
    }
    partitions = {
        key: load_dataframe_checkpoint(path) for key, path in paths.items()
    }
    for key, partition in partitions.items():
        assert len(partition) == configuration["actual_partition_counts"][key]
        assert partition["target_inspection_id"].is_unique
        assert partition["reference_date"].le(partition["prediction_date"]).all()
        assert partition["prediction_date"].lt(partition["target_inspection_date"]).all()

    train, validation, test = (partitions[k] for k in ("training", "validation", "test"))
    assert train["target_inspection_date"].lt(VALIDATION_START_DATE).all()
    assert validation["prediction_date"].ge(VALIDATION_START_DATE).all()
    assert validation["target_inspection_date"].lt(TEST_START_DATE).all()
    assert test["prediction_date"].ge(TEST_START_DATE).all()
    assert train["target_inspection_date"].max() < validation["prediction_date"].min()
    assert validation["target_inspection_date"].max() < test["prediction_date"].min()

    candidates = {key: extract_model_features(partition) for key, partition in partitions.items()}
    profile = profile_training_features(candidates["training"])
    _, excluded, active, numeric, categorical = select_training_features(profile)
    assert active == configuration["active_model_features"]
    assert numeric == configuration["active_numeric_features"]
    assert categorical == configuration["active_categorical_features"]
    assert excluded == configuration["excluded_model_features"]

    metadata_columns = list(dict.fromkeys(
        IDENTIFIER_COLUMNS + TARGET_AUDIT_COLUMNS
        + OUTCOME_AUDIT_COLUMNS + PREDICTION_METADATA_COLUMNS
    ))
    datasets = {}
    for key, partition in partitions.items():
        X = candidates[key][active].copy()
        y_reg = partition[REGRESSION_TARGET].astype("float64").copy()
        y_clf = partition[CLASSIFICATION_TARGET].astype("int8").copy()
        metadata = partition[metadata_columns].copy()
        assert X.index.equals(y_reg.index)
        assert X.index.equals(y_clf.index)
        assert X.index.equals(metadata.index)
        datasets[key] = (X, y_reg, y_clf, metadata)

    return {
        "configuration_path": configuration_path,
        "paths": paths,
        "partitions": partitions,
        "datasets": datasets,
        "active_features": active,
        "numeric_features": numeric,
        "categorical_features": categorical,
        "linear_preprocessor": build_model_preprocessor(numeric, categorical, scale_numeric=True),
        "tree_preprocessor": build_model_preprocessor(numeric, categorical, scale_numeric=False)
    }



def calculate_regression_metrics(
    y_true,
    y_pred
):
    """Calculate regression performance metrics."""

    return {
        "MAE": mean_absolute_error(
            y_true,
            y_pred
        ),

        "RMSE": np.sqrt(
            mean_squared_error(
                y_true,
                y_pred
            )
        ),

        "R2": r2_score(
            y_true,
            y_pred
        )
    }


def constrain_regression_predictions(
    predictions
):
    """Enforce the nonnegative inspection-score domain."""

    return np.maximum(
        np.asarray(predictions, dtype=float),
        0
    )


def build_regression_pipeline(
    estimator,
    preprocessing_type="tree",
    *,
    linear_preprocessor,
    tree_preprocessor
):
    """Construct an independent regression pipeline."""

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

        # Histogram gradient boosting requires dense input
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


def fit_and_evaluate_regressor(
    model_name,
    estimator,
    preprocessing_type,
    X_fit,
    y_fit,
    X_eval,
    y_eval,
    *,
    linear_preprocessor,
    tree_preprocessor
):
    """Fit and evaluate a regression pipeline."""

    pipeline = build_regression_pipeline(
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

    predictions = (
        constrain_regression_predictions(
            pipeline.predict(X_eval)
        )
    )

    metrics = calculate_regression_metrics(
        y_eval,
        predictions
    )

    result = {
        "model": model_name,

        **metrics,

        "fit_seconds": fit_seconds
    }

    return pipeline, predictions, result


def predict_historical_score(
    features,
    fallback_score
):
    """Predict using the latest available historical score."""

    predictions = (
        features["historical_latest_score"]
        .fillna(fallback_score)
        .to_numpy(dtype=float)
    )

    return constrain_regression_predictions(
        predictions
    )


def fit_historical_context_baseline(
    features,
    targets,
    aggregation="median"
):
    """Estimate target statistics by historical inspection type."""

    assert len(features) == len(targets)

    context_data = pd.DataFrame({
        "historical_context": (
            features[HISTORICAL_CONTEXT_COLUMN]
            .reset_index(drop=True)
        ),

        "target": np.asarray(targets)
    })

    context_statistics = (
        context_data
        .groupby(
            "historical_context",
            observed=True,
            dropna=True
        )["target"]
        .agg(aggregation)
    )

    return {
        str(context): float(value)
        for context, value in context_statistics.items()
    }


def predict_historical_context(
    features,
    context_statistics,
    fallback_value
):
    """Generate predictions using historical inspection context."""

    predictions = (
        features[HISTORICAL_CONTEXT_COLUMN]
        .astype("object")
        .map(context_statistics)
        .fillna(fallback_value)
        .to_numpy(dtype=float)
    )

    return predictions


def add_prediction_timing_groups(dataset):
    """Add evaluation groups for prediction timing and history age."""

    dataset = dataset.copy()

    assert dataset["history_age_days"].notna().all()

    assert dataset["history_age_days"].ge(0).all()

    dataset["prediction_timing_group"] = np.where(
        dataset["is_carried_forward"],

        "Carried-forward history",

        "Reference-date prediction"
    )

    dataset["history_age_group"] = pd.cut(
        dataset["history_age_days"],

        bins=HISTORY_AGE_BINS,

        labels=HISTORY_AGE_LABELS
    )

    assert dataset[
        "history_age_group"
    ].notna().all()

    return dataset


def summarize_regression_subgroups(
    dataset,
    group_column
):
    """Summarize regression errors across subgroups."""

    records = []

    for group_name, group in dataset.groupby(
        group_column,
        observed=True,
        dropna=False
    ):

        records.append({

            "group":
                str(group_name),

            "observations":
                len(group),

            "mean_actual_score":
                group["actual_score"].mean(),

            "mean_predicted_score":
                group["predicted_score"].mean(),

            "MAE":
                group["absolute_error"].mean(),

            "RMSE":
                np.sqrt(
                    np.mean(
                        group["residual"] ** 2
                    )
                ),

            "mean_residual":
                group["residual"].mean()
        })

    return pd.DataFrame(records)


def get_regression_model_specs():
    """Return fresh reference model configurations."""
    # Define initial regression configurations
    regression_model_specs = {

        "Linear Regression": {
            "estimator": LinearRegression(),

            "preprocessing": "linear",

            "model_group": "Linear"
        },

        "Ridge Regression": {
            "estimator": Ridge(
                alpha=10.0,
                solver="lsqr"
            ),

            "preprocessing": "linear",

            "model_group": "Regularized Linear"
        },

        "Random Forest": {
            "estimator": RandomForestRegressor(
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
            "estimator": HistGradientBoostingRegressor(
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

    return regression_model_specs


def get_regression_tuning_grid():
    """Return fresh reference model configurations."""
    # Define controlled hyperparameter experiments
    regression_tuning_grid = {

        "Ridge Regression": [
            {"alpha": 1.0},

            {"alpha": 100.0}
        ],

        "Random Forest": [
            {
                "max_depth": 8,
                "min_samples_leaf": 10
            },

            {
                "max_depth": 18,
                "min_samples_leaf": 3
            },

            {
                "max_depth": 12,
                "min_samples_leaf": 10,
                "max_features": 1.0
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
                "learning_rate": 0.1,
                "max_leaf_nodes": 63
            },

            {
                "max_iter": 150,
                "learning_rate": 0.1,
                "l2_regularization": 10.0
            }
        ]
    }

    return regression_tuning_grid
