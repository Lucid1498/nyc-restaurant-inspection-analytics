"""Compare clean pipeline outputs against a preserved, trusted reference project.

The reference is read-only. Full validation checks output inventories, table
values, configuration values, figures, checkpoint dependencies and fitted-model
predictions. Reported model fitting time is deliberately not an analytical
equivalence criterion. Other discrepancies are reported, not silently ignored.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import joblib
import numpy as np
import pandas as pd
from PIL import Image

RAW = "data/raw/DOHMH_New_York_City_Restaurant_Inspection_Results_20251022.csv"
CONFIG = "results/05_feature_engineering/modeling_preparation/modeling_configuration.json"
TEST_DATA = "data/processed/test_modeling_dataset.parquet"
FOLDERS = {
    "csv": ("results", "*.csv"),
    "json": ("results", "*.json"),
    "markdown": ("results", "*.md"),
    "figure": ("figures", "*.png"),
    "dataframe": ("data/processed", "*.parquet"),
    "model": ("artifacts/models", "*.joblib"),
    "dataframe_metadata": ("data/processed", "*.parquet.metadata.json"),
    "model_metadata": ("artifacts/models", "*.joblib.metadata.json"),
}
TIMING_REPORTS = {
    "results/06_regression/regression_initial_validation_comparison.csv",
    "results/06_regression/regression_hyperparameter_experiments.csv",
    "results/06_regression/regression_final_validation_comparison.csv",
    "results/07_classification/classification_initial_validation_comparison.csv",
    "results/07_classification/classification_hyperparameter_experiments.csv",
    "results/07_classification/classification_default_threshold_comparison.csv",
    "results/07_classification/classification_final_validation_comparison.csv",
}
# Numerical tolerance relative to analytical scale, not formatting or labels.
RTOL, ATOL = 1e-10, 1e-12
FLOAT_TOKEN = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safe_path(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path escapes project root: {relative}")
    return path


def inventory(root):
    result = {}
    for kind, (folder, pattern) in FOLDERS.items():
        result[kind] = {
            path.relative_to(root).as_posix()
            for path in (root / folder).rglob(pattern) if path.is_file()
        }
    return result


def close_float(a, b):
    return math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL)


def compare_json(a, b, location="$"):
    if type(a) is not type(b):
        raise AssertionError(f"{location}: types differ: {type(a).__name__} / {type(b).__name__}")
    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise AssertionError(f"{location}: keys differ")
        for key in a:
            compare_json(a[key], b[key], f"{location}.{key}")
    elif isinstance(a, list):
        if len(a) != len(b):
            raise AssertionError(f"{location}: list lengths differ")
        for index, (left, right) in enumerate(zip(a, b)):
            compare_json(left, right, f"{location}[{index}]")
    elif isinstance(a, float):
        if not (a == b or close_float(a, b)):
            raise AssertionError(f"{location}: {a!r} != {b!r}")
    elif a != b:
        raise AssertionError(f"{location}: {a!r} != {b!r}")


def compare_csv(reference, candidate, relative):
    # Read raw CSV field strings to preserve identifiers, labels, missing
    # markers and row/column order. Only numeric floating-point differences
    # are eligible for tolerance.
    a = pd.read_csv(reference, dtype=str, keep_default_na=False)
    b = pd.read_csv(candidate, dtype=str, keep_default_na=False)
    if a.columns.tolist() != b.columns.tolist() or a.shape != b.shape:
        raise AssertionError(f"CSV schema/shape differs: {a.shape} / {b.shape}")
    notes = []
    tolerated = 0
    for column in a.columns:
        left = a[column].to_numpy()
        right = b[column].to_numpy()
        if relative in TIMING_REPORTS and column == "fit_seconds":
            if not np.array_equal(left == "", right == ""):
                raise AssertionError("Fitting-time missingness changed")
            for values in (left, right):
                durations = np.array([float(v) for v in values if v != ""])
                if not (np.isfinite(durations).all() and (durations >= 0).all()):
                    raise AssertionError("Invalid fitting duration")
            if not np.array_equal(left, right):
                notes.append("fit_seconds differs (expected runtime variation)")
            continue
        # Identifier-like columns must never receive numerical tolerance.
        strict = (
            column.lower() in {"camis", "zipcode", "zip_code", "phone", "violation_code", "bbl", "bin"}
            or column.lower().endswith("_id")
        )
        for index in np.flatnonzero(left != right):
            x, y = str(left[index]), str(right[index])
            numeric_float = (
                not strict and FLOAT_TOKEN.fullmatch(x) and FLOAT_TOKEN.fullmatch(y)
                and any(char in x + y for char in ".eE")
            )
            if numeric_float and close_float(float(x), float(y)):
                tolerated += 1
            else:
                raise AssertionError(f"CSV row {index + 2}, {column}: {x!r} != {y!r}")
    if tolerated:
        notes.append(f"{tolerated} floating-point fields within tolerance")
    return "; ".join(notes) or "Equivalent"


def compare_dataframe(reference, candidate):
    a = pd.read_parquet(reference)
    b = pd.read_parquet(candidate)
    if a.columns.tolist() != b.columns.tolist() or a.shape != b.shape:
        raise AssertionError(f"Parquet schema/shape differs: {a.shape} / {b.shape}")
    pd.testing.assert_index_equal(a.index, b.index)
    for column in a.columns:
        float_column = pd.api.types.is_float_dtype(a[column].dtype)
        pd.testing.assert_series_equal(
            a[column], b[column], check_dtype=True,
            check_exact=not float_column, rtol=RTOL, atol=ATOL,
        )
    return f"{a.shape[0]:,} rows x {a.shape[1]} columns"


def compare_figure(reference, candidate):
    with Image.open(reference) as a, Image.open(candidate) as b:
        if a.size != b.size:
            raise AssertionError(f"Image dimensions differ: {a.size} / {b.size}")
        x = np.asarray(a.convert("RGBA"))
        y = np.asarray(b.convert("RGBA"))
        if not np.array_equal(x, y):
            changed = np.any(x != y, axis=2).mean()
            raise AssertionError(f"{changed:.6%} of rendered pixels differ; review figure")
    return "Rendered pixels identical"


def validate_manifest(root, relative, kind):
    path = safe_path(root, relative)
    manifest = path.with_suffix(path.suffix + ".metadata.json")
    metadata = read_json(manifest)
    if metadata["schema_version"] != 1 or metadata["artifact_type"] != kind:
        raise AssertionError("Unexpected metadata version or artifact type")
    if metadata["artifact_path"] != relative:
        raise AssertionError("Recorded artifact path does not match")
    if metadata["size_bytes"] != path.stat().st_size or metadata["sha256"] != sha256(path):
        raise AssertionError("Artifact size or SHA-256 mismatch")
    for dependency in metadata["dependencies"]:
        dep = safe_path(root, dependency["path"])
        if not dep.is_file() or sha256(dep) != dependency["sha256"]:
            raise AssertionError(f"Missing or outdated dependency: {dependency['path']}")
    if kind == "dataframe":
        import pyarrow.parquet as pq
        schema = pq.read_schema(path)
        details = metadata["details"]
        if pq.ParquetFile(path).metadata.num_rows != details["rows"]:
            raise AssertionError("Manifest row count mismatch")
        if schema.names != details["columns"]:
            raise AssertionError("Manifest column mismatch")
    return metadata


def get_model_features(root):
    config = read_json(root / CONFIG)
    columns = config["active_model_features"]
    data = pd.read_parquet(root / TEST_DATA, columns=columns)
    data = data[columns].copy()
    for column in config["active_numeric_features"]:
        data[column] = pd.to_numeric(data[column], errors="raise").astype("float64")
    for column in config["active_categorical_features"]:
        category = data[column].astype("object")
        data[column] = category.where(category.notna(), np.nan)
    return data


def compare_models(reference, candidate, relative):
    # Only use trusted locally generated model artifacts. Manifests have
    # already been verified by the caller; hashes alone do not establish trust.
    a = joblib.load(reference / relative)
    b = joblib.load(candidate / relative)
    X_ref = get_model_features(reference)
    X_new = get_model_features(candidate)
    pd.testing.assert_frame_equal(X_ref, X_new, check_exact=False, rtol=RTOL, atol=ATOL)
    if list(a.feature_names_in_) != list(b.feature_names_in_) or list(a.feature_names_in_) != X_ref.columns.tolist():
        raise AssertionError("Model feature schemas differ")
    if type(a.named_steps["model"]) is not type(b.named_steps["model"]):
        raise AssertionError("Fitted estimator types differ")
    if hasattr(a, "predict_proba"):
        np.testing.assert_array_equal(a.classes_, b.classes_)
        np.testing.assert_allclose(a.predict_proba(X_ref), b.predict_proba(X_new), rtol=RTOL, atol=ATOL)
        np.testing.assert_array_equal(a.predict(X_ref), b.predict(X_new))
        return f"Class labels and probabilities equivalent on {len(X_ref):,} observations"
    np.testing.assert_allclose(a.predict(X_ref), b.predict(X_new), rtol=RTOL, atol=ATOL)
    return f"Raw learned regression predictions equivalent on {len(X_ref):,} observations"


def preflight(reference, candidate):
    if reference == candidate or reference.is_relative_to(candidate) or candidate.is_relative_to(reference):
        raise ValueError("Reference and candidate must be separate, non-nested project roots.")
    for root in (reference, candidate):
        if not (root / "src/config.py").is_file():
            raise FileNotFoundError(f"Invalid project root: {root}")
    ref_hash = sha256(reference / RAW)
    if ref_hash != sha256(candidate / RAW):
        raise AssertionError("Raw dataset SHA-256 differs")
    expected = inventory(reference)
    for kind, files in expected.items():
        if not files:
            raise AssertionError(f"Reference inventory empty: {kind}")
        print(f"Reference {kind}: {len(files)}")
    for kind in ("dataframe", "model"):
        expected_manifests = {name + ".metadata.json" for name in expected[kind]}
        if expected_manifests != expected[kind + "_metadata"]:
            raise AssertionError(f"Reference {kind} metadata inventory mismatch")
        for name in sorted(expected[kind]):
            validate_manifest(reference, name, kind)
    print("Raw dataset SHA-256 equivalence: PASSED")
    print("Reference checkpoint integrity: PASSED")
    return expected, ref_hash


def full_validation(reference, candidate, expected, raw_hash):
    runs = candidate / "artifacts/pipeline_runs"
    summaries = sorted(runs.glob("*/run_summary.json"))
    if not summaries:
        raise RuntimeError("No pipeline execution summary found in candidate workspace.")
    latest = summaries[-1]
    summary = read_json(latest)
    if summary["status"] != "passed" or summary["raw_sha256"] != raw_hash:
        raise RuntimeError("Latest candidate pipeline execution was unsuccessful or used a different dataset.")
    if len(summary["stages"]) != 7 or any(s["status"] != "passed" for s in summary["stages"]):
        raise RuntimeError("Candidate pipeline did not execute all seven stages successfully.")
    if Path(summary["project_root"]).resolve() != candidate:
        raise RuntimeError("Pipeline summary project root does not match candidate root.")
    actual = inventory(candidate)
    records = []

    def record(category, relative, fn):
        try:
            detail = fn()
            records.append({"category": category, "path": relative, "status": "passed", "detail": detail})
        except Exception as error:
            detail = str(error)
            records.append({"category": category, "path": relative, "status": "failed", "detail": detail})
            print(f"FAILED [{category}] {relative}: {detail}", flush=True)

    for kind, files in expected.items():
        missing = sorted(files - actual[kind])
        extra = sorted(actual[kind] - files)
        for name in missing:
            records.append({"category": kind, "path": name, "status": "failed", "detail": "Missing candidate output"})
            print(f"MISSING [{kind}] {name}")
        for name in extra:
            records.append({"category": kind, "path": name, "status": "failed", "detail": "Unexpected candidate output"})
            print(f"EXTRA [{kind}] {name}")
        print(f"{kind}: reference={len(files)}, candidate={len(actual[kind])}", flush=True)

    for kind in ("csv", "json", "markdown", "figure", "dataframe"):
        for relative in sorted(expected[kind] & actual[kind]):
            a, b = reference / relative, candidate / relative
            if kind == "csv":
                record(kind, relative, lambda: compare_csv(a, b, relative))
            elif kind == "json":
                record(kind, relative, lambda: (compare_json(read_json(a), read_json(b)), "Equivalent")[1])
            elif kind == "markdown":
                def markdown():
                    if a.read_text(encoding="utf-8-sig") != b.read_text(encoding="utf-8-sig"):
                        raise AssertionError("Markdown content differs")
                    return "Equivalent"
                record(kind, relative, markdown)
            elif kind == "figure":
                record(kind, relative, lambda: compare_figure(a, b))
            else:
                record(kind, relative, lambda: compare_dataframe(a, b))

    valid_models = set()
    for kind in ("dataframe", "model"):
        for relative in sorted(expected[kind] & actual[kind]):
            def metadata():
                a = validate_manifest(reference, relative, kind)
                b = validate_manifest(candidate, relative, kind)
                # Creation times and dependency digests may differ after the
                # reviewed source correction; each was validated independently.
                compare_json(a["details"], b["details"])
                if {d["path"] for d in a["dependencies"]} != {d["path"] for d in b["dependencies"]}:
                    raise AssertionError("Checkpoint dependency path sets differ")
                if kind == "model":
                    valid_models.add(relative)
                return "Artifact, dependency hashes and manifest details validated"
            record(kind + "_metadata", relative + ".metadata.json", metadata)
    for relative in sorted(expected["model"] & actual["model"]):
        def model():
            if relative not in valid_models:
                raise AssertionError("Refusing to deserialize model with invalid manifest")
            return compare_models(reference, candidate, relative)
        record("model", relative, model)

    failures = [r for r in records if r["status"] != "passed"]
    report = {
        "status": "failed" if failures else "passed",
        "reference_root": str(reference), "candidate_root": str(candidate),
        "raw_sha256": raw_hash, "rtol": RTOL, "atol": ATOL,
        "reference_counts": {k: len(v) for k, v in expected.items()},
        "candidate_counts": {k: len(v) for k, v in actual.items()},
        "passed_checks": len(records) - len(failures), "failed_checks": len(failures),
        "checks": records,
    }
    report_path = latest.parent / "validation_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for entry in records:
        if entry["status"] == "passed" and "fit_seconds differs" in entry["detail"]:
            print(f"TIMING ONLY: {entry['path']}")
    print(f"Passed checks: {report['passed_checks']}")
    print(f"Failed checks: {report['failed_checks']}")
    print(f"Validation report: {report_path}")
    print("ANALYTICAL EQUIVALENCE:", report["status"].upper())
    return not failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", required=True, type=Path)
    parser.add_argument("--candidate-root", required=True, type=Path)
    parser.add_argument("--check-only", action="store_true", help="Validate the reference and raw inputs without requiring regenerated output")
    args = parser.parse_args()
    try:
        reference, candidate = args.reference_root.resolve(), args.candidate_root.resolve()
        expected, raw_hash = preflight(reference, candidate)
        if args.check_only:
            print("Validation preflight: PASSED")
            return 0
        return 0 if full_validation(reference, candidate, expected, raw_hash) else 1
    except (Exception, KeyboardInterrupt) as error:
        print(f"Validation stopped: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
