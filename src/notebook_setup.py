"""Shared initialization utilities for analytical notebooks."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from src.config import (
    PROJECT_ROOT,
    RANDOM_STATE,
    initialize_project_directories
)


# ============================================================
# Reproducibility settings
# ============================================================

def configure_reproducibility():
    """Initialize the project's random seed."""

    np.random.seed(RANDOM_STATE)


# ============================================================
# DataFrame display settings
# ============================================================

def configure_display():
    """Apply consistent DataFrame display formatting."""

    pd.set_option("display.max_columns", 50)
    pd.set_option("display.max_rows", 100)

    pd.set_option(
        "display.float_format",
        "{:,.3f}".format
    )


# ============================================================
# Visualization settings
# ============================================================

def configure_visualization():
    """Apply consistent analytical visualization settings."""

    sns.set_theme(
        style="whitegrid",
        palette="deep",
        context="notebook"
    )

    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "axes.titlesize": 14,
        "axes.labelsize": 12,
        "savefig.bbox": "tight"
    })


# ============================================================
# Notebook initialization
# ============================================================

def initialize_notebook():
    """Initialize shared analytical notebook settings."""

    initialize_project_directories()

    configure_reproducibility()
    configure_display()
    configure_visualization()

    print("Notebook initialization completed.")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Random state: {RANDOM_STATE}")