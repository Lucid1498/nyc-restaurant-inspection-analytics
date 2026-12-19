"""Centralized configuration for NYC restaurant inspection analytics."""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Repository paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
SRC_DIR = PROJECT_ROOT / "src"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"
DOCS_DIR = PROJECT_ROOT / "docs"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"

RAW_DATA_FILE = (
    RAW_DATA_DIR
    / "DOHMH_New_York_City_Restaurant_Inspection_Results_20251022.csv"
)


# ============================================================
# Analytical output organization
# ============================================================

OUTPUT_CATEGORIES = {
    "profiling": "01_data_profiling",
    "validation": "02_data_validation",
    "preparation": "03_data_preparation",
    "eda": "04_exploratory_analysis",
    "features": "05_feature_engineering",
    "regression": "06_regression",
    "classification": "07_classification",
    "interpretation": "08_model_interpretation"
}

FIGURE_PATHS = {
    category: FIGURES_DIR / folder
    for category, folder in OUTPUT_CATEGORIES.items()
}

RESULT_PATHS = {
    category: RESULTS_DIR / folder
    for category, folder in OUTPUT_CATEGORIES.items()
}

EDA_RESULTS_DIR = RESULT_PATHS["eda"]
EDA_FIGURES_DIR = FIGURE_PATHS["eda"]

FEATURE_RESULTS_DIR = RESULT_PATHS["features"]
FEATURE_FIGURES_DIR = FIGURE_PATHS["features"]

TARGET_RESULTS_DIR = FEATURE_RESULTS_DIR / "target_definition"
TARGET_FIGURES_DIR = FEATURE_FIGURES_DIR / "target_definition"

SPLIT_RESULTS_DIR = FEATURE_RESULTS_DIR / "modeling_preparation"
SPLIT_FIGURES_DIR = FEATURE_FIGURES_DIR / "modeling_preparation"

REG_RESULTS_DIR = RESULT_PATHS["regression"]
REG_FIGURES_DIR = FIGURE_PATHS["regression"]

CLF_RESULTS_DIR = RESULT_PATHS["classification"]
CLF_FIGURES_DIR = FIGURE_PATHS["classification"]

INTERP_RESULTS_DIR = RESULT_PATHS["interpretation"]
INTERP_FIGURES_DIR = FIGURE_PATHS["interpretation"]

SUMMARY_RESULTS_DIR = RESULTS_DIR / "09_project_summary"


# ============================================================
# Reproducibility and computational settings
# ============================================================

RANDOM_STATE = 42
MODEL_N_JOBS = 2


# ============================================================
# Data validation and domain configuration
# ============================================================

BOROUGH_ORDER = [
    "Bronx",
    "Brooklyn",
    "Manhattan",
    "Queens",
    "Staten Island"
]

VALID_BOROUGHS = set(BOROUGH_ORDER)

NYC_LATITUDE_BOUNDS = (40.45, 40.95)
NYC_LONGITUDE_BOUNDS = (-74.30, -73.65)

GRADE_ORDER = ["A", "B", "C"]
STANDARD_GRADES = set(GRADE_ORDER)

INSPECTION_KEY = [
    "camis",
    "inspection_date",
    "inspection_type"
]

DAY_KEY = [
    "camis",
    "inspection_date"
]


# ============================================================
# Exploratory analysis configuration
# ============================================================

EDA_START_DATE = pd.Timestamp("2022-01-01")

MIN_CUISINE_INSPECTIONS = 100
MIN_CUISINE_SCORED_INSPECTIONS = 100
MIN_CUISINE_GRADED_INSPECTIONS = 100

TOP_N_CUISINES = 15
TOP_N_VIOLATIONS = 15


# ============================================================
# Historical feature engineering configuration
# ============================================================

RECENT_SCORE_WINDOW = 3
RECENT_VIOLATION_WINDOW = 3

MIN_PRIOR_INSPECTION_DATES = 1
FEATURE_AUDIT_SAMPLE_SIZE = 100

IDENTIFIER_COLUMNS = [
    "camis",
    "reference_date"
]


# ============================================================
# Predictive target configuration
# ============================================================

UNFAVORABLE_SCORE_THRESHOLD = 14
HIGH_SCORE_THRESHOLD = 28

ELIGIBLE_TARGET_INSPECTION_TYPES = {
    "Cycle Inspection / Initial Inspection",
    "Cycle Inspection / Re-inspection"
}

REGRESSION_TARGET = "target_score"
CLASSIFICATION_TARGET = "target_unfavorable"

FINAL_TARGET_COLUMNS = [
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET
]

CLASS_LABELS = {
    0: "Favorable score",
    1: "Unfavorable score"
}

SEVERITY_ORDER = [
    "A-range score",
    "B-range score",
    "C-range score"
]

OUTCOME_AUDIT_COLUMNS = [
    "target_risk_label",
    "target_score_severity",
    "target_year"
]


# ============================================================
# Temporal partitioning configuration
# ============================================================

# Original design proportions retained for documentation.
# Actual partitions are determined by fixed cutoff dates.

TRAIN_FRACTION = 0.70
VALIDATION_FRACTION = 0.15
TEST_FRACTION = 0.15

TEMPORAL_SPLIT_METHOD = "fixed_cutoff_forecasting"

VALIDATION_START_DATE = pd.Timestamp("2025-01-15")
TEST_START_DATE = pd.Timestamp("2025-06-12")

PREDICTION_METADATA_COLUMNS = [
    "prediction_date",
    "history_age_days",
    "forecast_horizon_days",
    "is_carried_forward"
]


# ============================================================
# Predictive modeling configuration
# ============================================================

MISSING_CATEGORY_LABEL = "__MISSING__"

HISTORICAL_CONTEXT_COLUMN = (
    "historical_latest_inspection_type"
)

REGRESSION_SELECTION_METRIC = "MAE"
CLASSIFICATION_SELECTION_METRIC = "F1"

DEFAULT_CLASSIFICATION_THRESHOLD = 0.50

CLASSIFICATION_THRESHOLD_GRID = np.round(
    np.arange(0.10, 0.91, 0.05),
    2
)

HISTORY_AGE_BINS = [
    -1, 0, 90, 180, 365, np.inf
]

HISTORY_AGE_LABELS = [
    "0 days",
    "1-90 days",
    "91-180 days",
    "181-365 days",
    "366+ days"
]


# ============================================================
# Model interpretation configuration
# ============================================================

PERMUTATION_REPEATS = 5
PERMUTATION_MAX_OBSERVATIONS = 3000
TOP_IMPORTANCE_FEATURES = 15


# ============================================================
# Directory initialization
# ============================================================

def initialize_project_directories():
    """Create required project output directories."""

    directories = [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        MODELS_DIR,
        DOCS_DIR,
        *FIGURE_PATHS.values(),
        *RESULT_PATHS.values(),
        TARGET_RESULTS_DIR,
        TARGET_FIGURES_DIR,
        SPLIT_RESULTS_DIR,
        SPLIT_FIGURES_DIR,
        SUMMARY_RESULTS_DIR
    ]

    for directory in directories:
        directory.mkdir(
            parents=True,
            exist_ok=True
        )