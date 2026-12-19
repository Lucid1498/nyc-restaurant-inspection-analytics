"""Checkpoint storage and integrity validation utilities."""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from src.config import PROJECT_ROOT


CHECKPOINT_SCHEMA_VERSION = 1


# ============================================================
# Path and integrity utilities
# ============================================================

def resolve_project_path(path):
    """Resolve a path within the project repository."""

    resolved = (PROJECT_ROOT / Path(path)).resolve()

    if not resolved.is_relative_to(PROJECT_ROOT):
        raise ValueError(
            f"Path is outside the project repository: {resolved}"
        )

    return resolved


def calculate_file_hash(path):
    """Calculate the SHA-256 fingerprint of a file."""

    path = resolve_project_path(path)

    sha256 = hashlib.sha256()

    with path.open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(block)

    return sha256.hexdigest()


def metadata_path(path):
    """Return the metadata path associated with a checkpoint."""

    path = resolve_project_path(path)

    return path.with_suffix(
        path.suffix + ".metadata.json"
    )


# ============================================================
# Checkpoint metadata
# ============================================================

def write_checkpoint_metadata(
    path,
    artifact_type,
    dependencies=(),
    details=None
):
    """Record artifact integrity and upstream dependencies."""

    path = resolve_project_path(path)

    dependency_records = []

    for dependency in dependencies:

        dependency = resolve_project_path(dependency)

        dependency_records.append({
            "path": dependency.relative_to(
                PROJECT_ROOT
            ).as_posix(),

            "sha256": calculate_file_hash(dependency)
        })

    metadata = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,

        "artifact_type": artifact_type,

        "artifact_path": path.relative_to(
            PROJECT_ROOT
        ).as_posix(),

        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "sha256": calculate_file_hash(path),

        "size_bytes": path.stat().st_size,

        "dependencies": dependency_records,

        "details": details or {}
    }

    with metadata_path(path).open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    return metadata


def validate_checkpoint(
    path,
    expected_type=None
):
    """Validate a checkpoint and its recorded dependencies."""

    path = resolve_project_path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. "
            "Execute the required upstream notebook."
        )

    manifest = metadata_path(path)

    if not manifest.is_file():
        raise FileNotFoundError(
            f"Checkpoint metadata not found: {manifest}. "
            "Regenerate the checkpoint using the modular workflow."
        )

    with manifest.open(
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    if metadata["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported checkpoint metadata version."
        )

    if metadata["artifact_path"] != path.relative_to(
        PROJECT_ROOT
    ).as_posix():
        raise ValueError(
            f"Checkpoint metadata path mismatch: {path.name}"
        )

    if (
        expected_type is not None
        and metadata["artifact_type"] != expected_type
    ):
        raise ValueError(
            f"Unexpected checkpoint type: {path.name}"
        )

    if calculate_file_hash(path) != metadata["sha256"]:
        raise ValueError(
            f"Checkpoint integrity verification failed: {path.name}"
        )

    for dependency in metadata["dependencies"]:

        dependency_path = resolve_project_path(
            dependency["path"]
        )

        if not dependency_path.is_file():
            raise FileNotFoundError(
                f"Missing checkpoint dependency: {dependency_path}"
            )

        if (
            calculate_file_hash(dependency_path)
            != dependency["sha256"]
        ):
            raise ValueError(
                f"Outdated checkpoint: {path.name}. "
                f"Dependency has changed: {dependency_path.name}"
            )

    return metadata


# ============================================================
# DataFrame checkpoint management
# ============================================================

def save_dataframe_checkpoint(
    dataframe,
    path,
    dependencies=()
):
    """Save a DataFrame as a Parquet checkpoint."""

    path = resolve_project_path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    dataframe.to_parquet(
        path,
        index=False
    )

    write_checkpoint_metadata(
        path=path,

        artifact_type="dataframe",

        dependencies=dependencies,

        details={
            "rows": len(dataframe),
            "columns": dataframe.columns.tolist()
        }
    )

    return path


def load_dataframe_checkpoint(path):
    """Load and validate a Parquet checkpoint."""

    path = resolve_project_path(path)

    metadata = validate_checkpoint(
        path,
        expected_type="dataframe"
    )

    dataframe = pd.read_parquet(path)

    if len(dataframe) != metadata["details"]["rows"]:
        raise ValueError(
            f"Checkpoint row count mismatch: {path.name}"
        )

    if dataframe.columns.tolist() != metadata["details"]["columns"]:
        raise ValueError(
            f"Checkpoint column mismatch: {path.name}"
        )

    return dataframe


# ============================================================
# Fitted model checkpoint management
# ============================================================

def save_model_checkpoint(
    model,
    path,
    dependencies=(),
    details=None
):
    """Save a fitted model or preprocessing pipeline."""

    path = resolve_project_path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(
        model,
        path,
        compress=3
    )

    write_checkpoint_metadata(
        path=path,

        artifact_type="model",

        dependencies=dependencies,

        details=details
    )

    return path


def load_model_checkpoint(path):
    """Load a validated, trusted local model checkpoint."""

    path = resolve_project_path(path)

    validate_checkpoint(
        path,
        expected_type="model"
    )

    return joblib.load(path)