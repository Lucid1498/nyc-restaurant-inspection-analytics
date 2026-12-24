"""Predictive target eligibility, chronological partitions, and model preprocessing.

Preserves the corrected fixed-cutoff evaluation protocol. Future inspection
attributes are never included in the historical predictor allowlist.
"""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from src.config import (
    REGRESSION_TARGET, CLASSIFICATION_TARGET, CLASS_LABELS,
    UNFAVORABLE_SCORE_THRESHOLD, HIGH_SCORE_THRESHOLD,
    ELIGIBLE_TARGET_INSPECTION_TYPES, SEVERITY_ORDER,
    MISSING_CATEGORY_LABEL
)
from src.feature_engineering import (
    FEATURE_COLUMNS, NUMERIC_FEATURE_COLUMNS,
    CATEGORICAL_FEATURE_COLUMNS, feature_group_lookup
)



def build_eligible_population(df_prediction_candidates):
    """Apply sequential eligibility filters; return retained, excluded and audit tables."""
    # Initialize candidate population
    df_modeling = (
        df_prediction_candidates.copy()
    )

    initial_candidate_count = len(
        df_modeling
    )

    target_eligibility_audit = []

    excluded_candidate_parts = []

    def apply_target_eligibility(
        dataset,
        eligibility_mask,
        criterion
    ):
        """Apply a sequential modeling eligibility criterion."""

        eligibility_mask = (
            eligibility_mask
            .fillna(False)
            .astype(bool)
        )

        starting_count = len(dataset)

        excluded_rows = (
            dataset.loc[
                ~eligibility_mask
            ].copy()
        )

        excluded_rows[
            "target_exclusion_reason"
        ] = criterion

        retained_rows = (
            dataset.loc[
                eligibility_mask
            ].copy()
        )

        excluded_candidate_parts.append(
            excluded_rows
        )

        target_eligibility_audit.append({
            "criterion": criterion,

            "starting_candidates":
                starting_count,

            "excluded_candidates":
                len(excluded_rows),

            "retained_candidates":
                len(retained_rows),

            "retained_pct_of_initial":
                len(retained_rows)
                / initial_candidate_count
                * 100
        })

        return retained_rows

    assert initial_candidate_count > 0

    # Reset eligibility objects for reproducible execution
    df_modeling = (
        df_prediction_candidates.copy()
    )

    target_eligibility_audit.clear()

    excluded_candidate_parts.clear()

    # Criterion 1: Valid chronological relationship
    df_modeling = apply_target_eligibility(
        df_modeling,

        df_modeling[
            "target_inspection_date"
        ].gt(
            df_modeling["reference_date"]
        ),

        "Invalid chronological relationship"
    )

    # Criterion 2: Single-event target date
    df_modeling = apply_target_eligibility(
        df_modeling,

        df_modeling[
            "target_daily_inspection_count"
        ].eq(1),

        "Multiple-event or ambiguous target date"
    )

    # Criterion 3: Available target inspection identifier
    df_modeling = apply_target_eligibility(
        df_modeling,

        df_modeling[
            "target_inspection_id"
        ].notna(),

        "Unavailable target inspection identifier"
    )

    # Criterion 4: Eligible target inspection type
    df_modeling = apply_target_eligibility(
        df_modeling,

        df_modeling[
            "target_inspection_type"
        ].isin(
            ELIGIBLE_TARGET_INSPECTION_TYPES
        ),

        "Ineligible target inspection type"
    )

    # Criterion 5: Available target score
    df_modeling = apply_target_eligibility(
        df_modeling,

        df_modeling[
            REGRESSION_TARGET
        ].notna(),

        "Unavailable target inspection score"
    )

    # Criterion 6: Valid numerical target score
    valid_target_scores = (
        np.isfinite(
            df_modeling[
                REGRESSION_TARGET
            ].astype(float)
        )
        & df_modeling[
            REGRESSION_TARGET
        ].ge(0)
    )

    df_modeling = apply_target_eligibility(
        df_modeling,

        valid_target_scores,

        "Invalid numerical target score"
    )

    # Organize final eligible observations
    df_modeling = (
        df_modeling
        .sort_values(
            [
                "target_inspection_date",
                "camis",
                "reference_date"
            ]
        )
        .reset_index(drop=True)
    )

    # Consolidate excluded prediction candidates
    df_excluded_candidates = (
        pd.concat(
            excluded_candidate_parts,
            ignore_index=True
        )
    )

    target_eligibility_audit_df = pd.DataFrame(
        target_eligibility_audit
    )

    # Validate population reconciliation
    assert (
        len(df_modeling)
        + len(df_excluded_candidates)
        == initial_candidate_count
    )

    assert (
        target_eligibility_audit_df[
            "excluded_candidates"
        ].sum()
        == len(df_excluded_candidates)
    )

    assert not df_modeling.empty

    return df_modeling, df_excluded_candidates, target_eligibility_audit_df


def construct_predictive_targets(df_modeling):
    """Construct score, binary outcome, descriptive severity and target year."""
    df_modeling = df_modeling.copy()

    df_modeling[REGRESSION_TARGET] = (
        df_modeling[
            REGRESSION_TARGET
        ].astype(float)
    )

    df_modeling[CLASSIFICATION_TARGET] = (
        df_modeling[
            REGRESSION_TARGET
        ]
        .ge(
            UNFAVORABLE_SCORE_THRESHOLD
        )
        .astype("int8")
    )

    df_modeling["target_risk_label"] = (
        df_modeling[
            CLASSIFICATION_TARGET
        ]
        .map(CLASS_LABELS)
    )

    assert set(
        df_modeling[
            CLASSIFICATION_TARGET
        ].unique()
    ) == {0, 1}

    df_modeling[
        "target_score_severity"
    ] = pd.cut(
        df_modeling[
            REGRESSION_TARGET
        ],

        bins=[
            0,
            UNFAVORABLE_SCORE_THRESHOLD,
            HIGH_SCORE_THRESHOLD,
            np.inf
        ],

        labels=SEVERITY_ORDER,

        right=False,

        include_lowest=True
    )

    assert df_modeling[
        "target_score_severity"
    ].notna().all()

    df_modeling["target_year"] = (
        df_modeling[
            "target_inspection_date"
        ].dt.year
    )

    return df_modeling


def create_fixed_cutoff_partitions(
    dataset,
    validation_start,
    test_start
):
    """Create chronologically valid forecasting partitions."""

    validation_start = pd.Timestamp(validation_start)
    test_start = pd.Timestamp(test_start)

    assert validation_start < test_start

    dataset = dataset.copy()

    assert (
        dataset["reference_date"]
        < dataset["target_inspection_date"]
    ).all()

    target_dates = dataset["target_inspection_date"]

    partition_masks = {
        "Training": (
            target_dates < validation_start
        ),

        "Validation": (
            target_dates.ge(validation_start)
            & target_dates.lt(test_start)
        ),

        "Test": (
            target_dates.ge(test_start)
        )
    }

    retained_partitions = {}
    excluded_parts = []

    for partition_name, mask in partition_masks.items():

        partition = dataset.loc[mask].copy()

        # Training predictions originate at the reference date.
        partition["prediction_date"] = (
            partition["reference_date"]
        )

        # Evaluation predictions cannot precede model availability.
        if partition_name != "Training":

            cutoff = (
                validation_start
                if partition_name == "Validation"
                else test_start
            )

            partition["prediction_date"] = (
                partition["reference_date"]
                .clip(lower=cutoff)
            )

        # Establish prediction timing metadata
        partition["history_age_days"] = (
            partition["prediction_date"]
            - partition["reference_date"]
        ).dt.days

        partition["forecast_horizon_days"] = (
            partition["target_inspection_date"]
            - partition["prediction_date"]
        ).dt.days

        partition["is_carried_forward"] = (
            partition["history_age_days"].gt(0)
        )

        # Exclude outcomes occurring on the prediction date
        valid_mask = (
            partition["prediction_date"]
            < partition["target_inspection_date"]
        )

        excluded = partition.loc[~valid_mask].copy()

        excluded["boundary_exclusion_reason"] = (
            f"Outcome on {partition_name.lower()} prediction boundary"
        )

        excluded_parts.append(excluded)

        retained_partitions[partition_name] = (
            partition.loc[valid_mask]
            .reset_index(drop=True)
        )

    excluded_dataset = pd.concat(
        excluded_parts,
        ignore_index=True
    )

    # Verify observation reconciliation
    assert (
        sum(
            len(partition)
            for partition in retained_partitions.values()
        )
        + len(excluded_dataset)
        == len(dataset)
    )

    assert all(
        not partition.empty
        for partition in retained_partitions.values()
    )

    return retained_partitions, excluded_dataset


def extract_model_features(dataset):
    """Extract approved predictors with compatible data types."""

    features = dataset[
        FEATURE_COLUMNS
    ].copy()

    # Standardize numerical predictors
    for column in NUMERIC_FEATURE_COLUMNS:

        features[column] = (
            pd.to_numeric(
                features[column],
                errors="raise"
            )
            .astype("float64")
        )

    # Standardize categorical predictors and missing values
    for column in CATEGORICAL_FEATURE_COLUMNS:

        category_values = (
            features[column]
            .astype("object")
        )

        features[column] = (
            category_values.where(
                category_values.notna(),
                np.nan
            )
        )

    return features


def profile_training_features(X_train_candidates):
    """Profile missingness and variation on the training partition only."""
    # Profile candidate predictors using training data only
    training_feature_profile = pd.DataFrame({
        "feature":
            FEATURE_COLUMNS,

        "feature_type": [
            "Categorical"
            if column in CATEGORICAL_FEATURE_COLUMNS
            else "Numerical"

            for column in FEATURE_COLUMNS
        ],

        "non_null_count": (
            X_train_candidates
            .notna()
            .sum()
            .values
        ),

        "missing_count": (
            X_train_candidates
            .isna()
            .sum()
            .values
        ),

        "missing_pct": (
            X_train_candidates
            .isna()
            .mean()
            .mul(100)
            .values
        ),

        "distinct_non_null_values": (
            X_train_candidates
            .nunique(dropna=True)
            .values
        )
    })

    # Identify completely missing predictors
    training_feature_profile[
        "all_missing"
    ] = (
        training_feature_profile[
            "non_null_count"
        ].eq(0)
    )

    # Identify constant predictors without missing observations
    training_feature_profile[
        "constant_feature"
    ] = (
        training_feature_profile[
            "distinct_non_null_values"
        ].eq(1)

        & training_feature_profile[
            "missing_count"
        ].eq(0)
    )

    # Determine active predictor eligibility
    training_feature_profile[
        "retained_for_modeling"
    ] = ~(
        training_feature_profile[
            "all_missing"
        ]

        | training_feature_profile[
            "constant_feature"
        ]
    )

    training_feature_profile[
        "feature_group"
    ] = (
        training_feature_profile[
            "feature"
        ].map(
            feature_group_lookup
        )
    )

    return training_feature_profile


def select_training_features(training_feature_profile):
    """Return the active predictor schema and exclusion report."""
    # Identify excluded training predictors
    excluded_feature_summary = (
        training_feature_profile.loc[
            ~training_feature_profile[
                "retained_for_modeling"
            ]
        ].copy()
    )

    excluded_feature_summary[
        "exclusion_reason"
    ] = np.where(

        excluded_feature_summary[
            "all_missing"
        ],

        "Completely missing in training data",

        "Constant in training data"
    )

    EXCLUDED_MODEL_FEATURES = (
        excluded_feature_summary[
            "feature"
        ].tolist()
    )

    # Define active modeling feature allowlist
    MODEL_FEATURE_COLUMNS = [
        column
        for column in FEATURE_COLUMNS
        if column not in EXCLUDED_MODEL_FEATURES
    ]

    MODEL_NUMERIC_FEATURES = [
        column
        for column in NUMERIC_FEATURE_COLUMNS
        if column in MODEL_FEATURE_COLUMNS
    ]

    MODEL_CATEGORICAL_FEATURES = [
        column
        for column in CATEGORICAL_FEATURE_COLUMNS
        if column in MODEL_FEATURE_COLUMNS
    ]

    assert MODEL_FEATURE_COLUMNS

    assert set(
        MODEL_NUMERIC_FEATURES
    ).isdisjoint(
        MODEL_CATEGORICAL_FEATURES
    )

    assert (
        set(MODEL_NUMERIC_FEATURES)
        | set(MODEL_CATEGORICAL_FEATURES)
    ) == set(MODEL_FEATURE_COLUMNS)

    return excluded_feature_summary, EXCLUDED_MODEL_FEATURES, MODEL_FEATURE_COLUMNS, MODEL_NUMERIC_FEATURES, MODEL_CATEGORICAL_FEATURES


def build_model_preprocessor(
    MODEL_NUMERIC_FEATURES,
    MODEL_CATEGORICAL_FEATURES,
    scale_numeric=False
):
    """Construct an unfitted model preprocessing transformer."""

    transformers = []

    # Numerical preprocessing
    if MODEL_NUMERIC_FEATURES:

        numeric_steps = [
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True,
                    keep_empty_features=True
                )
            )
        ]

        # Scale numerical inputs for linear models
        if scale_numeric:

            numeric_steps.append((
                "scaler",
                StandardScaler()
            ))

        numeric_pipeline = Pipeline(
            steps=numeric_steps
        )

        transformers.append((
            "numeric",
            numeric_pipeline,
            MODEL_NUMERIC_FEATURES
        ))

    # Categorical preprocessing
    if MODEL_CATEGORICAL_FEATURES:

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value=MISSING_CATEGORY_LABEL,
                        keep_empty_features=True
                    )
                ),

                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=True
                    )
                )
            ]
        )

        transformers.append((
            "categorical",
            categorical_pipeline,
            MODEL_CATEGORICAL_FEATURES
        ))

    # Combine numerical and categorical transformations
    preprocessor = ColumnTransformer(
        transformers=transformers,

        remainder="drop",

        sparse_threshold=1.0,

        verbose_feature_names_out=True
    )

    return preprocessor


def matrix_contains_only_finite_values(matrix):
    """Validate numerical values without densifying sparse data."""

    if sparse.issparse(matrix):

        values = matrix.data

    else:

        values = np.asarray(matrix)

    return np.isfinite(values).all()
