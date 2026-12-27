"""Shared pytest configuration and fixtures."""

import os
from pathlib import Path

import pytest


# Enable visualization testing without a graphical interface.
os.environ.setdefault("MPLBACKEND", "Agg")


@pytest.fixture(scope="session")
def project_root():
    """Return the root directory of the project."""

    return Path(__file__).resolve().parents[1]
