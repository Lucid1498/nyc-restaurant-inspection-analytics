"""Validate the modular project structure and importability."""

import ast
import importlib
import json
from pathlib import Path

import pytest


MODULE_NAMES = [
    "config",
    "checkpoints",
    "notebook_setup",
    "data_acquisition",
    "data_validation",
    "data_preparation",
    "feature_engineering",
    "modeling_preparation",
    "regression",
    "classification",
    "model_interpretation"
]


NOTEBOOK_NAMES = [
    "01_data_acquisition_and_preparation.ipynb",
    "02_exploratory_data_analysis.ipynb",
    "03_historical_feature_engineering.ipynb",
    "04_target_definition_and_modeling_preparation.ipynb",
    "05_regression_modeling.ipynb",
    "06_classification_modeling.ipynb",
    "07_model_interpretation_and_conclusions.ipynb"
]


@pytest.mark.parametrize("module_name", MODULE_NAMES)
def test_source_module_imports(module_name, project_root):
    """Verify that each project module can be imported."""

    module = importlib.import_module(
        f"src.{module_name}"
    )

    assert module is not None

    assert (
        Path(module.__file__).resolve().parent
        == project_root / "src"
    )


@pytest.mark.parametrize("notebook_name", NOTEBOOK_NAMES)
def test_notebook_structure(notebook_name, project_root):
    """Verify notebook availability and Python syntax."""

    notebook_path = (
        project_root
        / "notebooks"
        / notebook_name
    )

    assert notebook_path.is_file()

    notebook = json.loads(
        notebook_path.read_text(
            encoding="utf-8-sig"
        )
    )

    assert notebook["nbformat"] == 4
    assert notebook["cells"]

    code_cells = [
        cell
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]

    assert code_cells

    for index, cell in enumerate(code_cells, start=1):

        source = "".join(cell["source"])

        ast.parse(
            source,
            filename=f"{notebook_name}:code_cell_{index}"
        )


def test_project_root_configuration(project_root):
    """Verify centralized project directory resolution."""

    from src.config import PROJECT_ROOT

    assert PROJECT_ROOT.resolve() == project_root
