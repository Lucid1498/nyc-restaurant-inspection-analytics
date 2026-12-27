"""Checkpoint integrity tests confined to disposable temporary directories.

The checkpoint module's project root is patched only within each test.
No real project artifact, model, source file or dataset is modified.
"""
from contextlib import contextmanager
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from sklearn.linear_model import LinearRegression

from src import checkpoints as cp


@contextmanager
def isolated_project():
    with TemporaryDirectory(prefix="nyc-inspection-checkpoint-test-") as directory:
        root = Path(directory).resolve()
        with patch.object(cp, "PROJECT_ROOT", root):
            yield root


def sample_frame():
    return pd.DataFrame({"score": [12., np.nan, 25.], "date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"])})


def test_dataframe_checkpoint_round_trip_preserves_values_schema_and_manifest():
    with isolated_project() as root:
        source = root / "source.txt"
        source.write_text("synthetic dependency", encoding="utf-8")
        expected = sample_frame()
        path = cp.save_dataframe_checkpoint(expected, "data/sample.parquet", dependencies=[source])
        assert_frame_equal(cp.load_dataframe_checkpoint(path), expected)
        metadata = cp.validate_checkpoint(path, expected_type="dataframe")
        assert metadata["details"]["rows"] == 3
        assert metadata["details"]["columns"] == ["score", "date"]
        assert metadata["artifact_path"] == "data/sample.parquet"
        assert metadata["sha256"] == cp.calculate_file_hash(path)
        assert metadata["dependencies"][0]["path"] == "source.txt"


def test_model_checkpoint_round_trip_preserves_fitted_predictions():
    with isolated_project():
        X = np.array([[1.], [2.], [3.]])
        model = LinearRegression().fit(X, [2., 4., 6.])
        path = cp.save_model_checkpoint(model, "models/test.joblib", details={"model_name": "synthetic"})
        restored = cp.load_model_checkpoint(path)
        np.testing.assert_allclose(restored.predict(X), model.predict(X), atol=1e-12)
        assert cp.validate_checkpoint(path, expected_type="model")["details"]["model_name"] == "synthetic"


def test_modified_dataframe_artifact_is_rejected_before_loading():
    with isolated_project():
        path = cp.save_dataframe_checkpoint(sample_frame(), "data/sample.parquet")
        with path.open("ab") as stream:
            stream.write(b"corruption")
        with TestCase().assertRaisesRegex(ValueError, "integrity verification failed"):
            cp.load_dataframe_checkpoint(path)


def test_modified_model_is_rejected_before_deserialization():
    with isolated_project():
        model = LinearRegression().fit([[1.], [2.]], [2., 4.])
        path = cp.save_model_checkpoint(model, "models/test.joblib")
        with path.open("ab") as stream:
            stream.write(b"corruption")
        with patch.object(cp.joblib, "load") as unsafe_load:
            with TestCase().assertRaisesRegex(ValueError, "integrity verification failed"):
                cp.load_model_checkpoint(path)
            unsafe_load.assert_not_called()


def test_changed_and_missing_dependencies_are_rejected():
    with isolated_project() as root:
        source = root / "dependency.txt"
        source.write_text("original", encoding="utf-8")
        path = cp.save_dataframe_checkpoint(sample_frame(), "data/sample.parquet", dependencies=[source])
        source.write_text("changed", encoding="utf-8")
        with TestCase().assertRaisesRegex(ValueError, "Outdated checkpoint"):
            cp.validate_checkpoint(path)
        source.unlink()
        with TestCase().assertRaisesRegex(FileNotFoundError, "Missing checkpoint dependency"):
            cp.validate_checkpoint(path)


def test_missing_artifact_and_missing_metadata_are_rejected():
    with isolated_project():
        with TestCase().assertRaisesRegex(FileNotFoundError, "Checkpoint not found"):
            cp.load_dataframe_checkpoint("missing.parquet")
        path = cp.save_dataframe_checkpoint(sample_frame(), "data/sample.parquet")
        cp.metadata_path(path).unlink()
        with TestCase().assertRaisesRegex(FileNotFoundError, "Checkpoint metadata not found"):
            cp.load_dataframe_checkpoint(path)


def test_wrong_artifact_type_and_incorrect_manifest_row_count_are_rejected():
    with isolated_project():
        path = cp.save_dataframe_checkpoint(sample_frame(), "data/sample.parquet")
        with TestCase().assertRaisesRegex(ValueError, "Unexpected checkpoint type"):
            cp.validate_checkpoint(path, expected_type="model")
        manifest = cp.metadata_path(path)
        metadata = json.loads(manifest.read_text(encoding="utf-8"))
        metadata["details"]["rows"] = 99
        manifest.write_text(json.dumps(metadata), encoding="utf-8")
        with TestCase().assertRaisesRegex(ValueError, "Checkpoint row count mismatch"):
            cp.load_dataframe_checkpoint(path)


def test_checkpoint_paths_cannot_escape_isolated_project_root():
    with isolated_project() as root:
        with TestCase().assertRaisesRegex(ValueError, "outside the project repository"):
            cp.resolve_project_path("../outside.parquet")
        with TestCase().assertRaisesRegex(ValueError, "outside the project repository"):
            cp.resolve_project_path(root.parent / "outside.parquet")
