"""Execute the seven analytical notebooks using the invoking Python environment.

By default a full run requires a clean output workspace. Existing reports,
figures, processed datasets and fitted models are never removed by this script.
Run against a disposable worktree or clean copy, not the reference repository.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter
import uuid

NOTEBOOKS = (
    "01_data_acquisition_and_preparation.ipynb",
    "02_exploratory_data_analysis.ipynb",
    "03_historical_feature_engineering.ipynb",
    "04_target_definition_and_modeling_preparation.ipynb",
    "05_regression_modeling.ipynb",
    "06_classification_modeling.ipynb",
    "07_model_interpretation_and_conclusions.ipynb",
)
RAW_FILENAME = "DOHMH_New_York_City_Restaurant_Inspection_Results_20251022.csv"
OUTPUT_FOLDERS = ("results", "figures", "data/processed", "artifacts/models")


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256")
    return digest.hexdigest()


def preflight(root: Path) -> list[Path]:
    """Check input paths and required packages without running analysis."""
    if not (root / "src/config.py").is_file():
        raise FileNotFoundError(f"Invalid project root: {root}")
    raw = root / "data/raw" / RAW_FILENAME
    if not raw.is_file() or raw.stat().st_size == 0:
        raise FileNotFoundError(f"Reference CSV missing or empty: {raw}")
    paths = [root / "notebooks" / name for name in NOTEBOOKS]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing notebook: {path}")
        notebook = json.loads(path.read_text(encoding="utf-8-sig"))
        if notebook.get("nbformat") != 4 or not notebook.get("cells"):
            raise ValueError(f"Invalid notebook: {path}")
    for dependency in ("nbconvert", "ipykernel", "jupyter_client"):
        if importlib.util.find_spec(dependency) is None:
            raise RuntimeError(
                f"Missing {dependency}. Install requirements-dev.txt in this environment."
            )
    print(f"Project root: {root}", flush=True)
    print(f"Python interpreter: {sys.executable}", flush=True)
    print(f"Raw dataset size: {raw.stat().st_size:,} bytes", flush=True)
    print(f"Notebook inputs: {len(paths)}", flush=True)
    return paths


def require_clean_outputs(root: Path) -> None:
    """Reject pre-existing outputs; never delete or overwrite them."""
    existing = []
    for folder in OUTPUT_FOLDERS:
        for path in (root / folder).rglob("*"):
            if path.is_file() and path.name != ".gitkeep":
                existing.append(path.relative_to(root).as_posix())
    if existing:
        preview = "\n".join(f"  {name}" for name in sorted(existing)[:10])
        raise RuntimeError(
            f"Refusing full run: {len(existing)} existing output files.\n"
            f"{preview}\nUse a clean isolated workspace; do not delete reference results."
        )


def create_kernel(temp: Path) -> tuple[str, dict[str, str]]:
    """Register a private temporary kernelspec tied to sys.executable."""
    name = "nyc-inspection-" + uuid.uuid4().hex
    spec_dir = temp / "jupyter" / "kernels" / name
    spec_dir.mkdir(parents=True)
    spec = {
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "NYC restaurant inspection pipeline",
        "language": "python",
    }
    (spec_dir / "kernel.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    env = os.environ.copy()
    private_path = str(temp / "jupyter")
    env["JUPYTER_PATH"] = private_path + (
        os.pathsep + env["JUPYTER_PATH"] if env.get("JUPYTER_PATH") else ""
    )
    env["PYTHONUNBUFFERED"] = "1"
    return name, env


def validate_execution(path: Path) -> int:
    """Verify every nonempty code cell has executed without an error."""
    notebook = json.loads(path.read_text(encoding="utf-8-sig"))
    count = 0
    for index, cell in enumerate(notebook["cells"], start=1):
        if cell["cell_type"] != "code":
            continue
        if "".join(cell.get("source", "")).strip():
            if cell.get("execution_count") is None:
                raise RuntimeError(f"Unexecuted cell {index} in {path.name}")
            count += 1
        if any(out.get("output_type") == "error" for out in cell.get("outputs", [])):
            raise RuntimeError(f"Execution error in cell {index} of {path.name}")
    if count == 0:
        raise RuntimeError(f"No executed code cells in {path.name}")
    return count


def run_notebook(source: Path, destination: Path, log: Path, kernel: str,
                 env: dict[str, str], timeout: int) -> int:
    """Execute a notebook in a new kernel and preserve source notebook bytes."""
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute",
        f"--ExecutePreprocessor.kernel_name={kernel}",
        f"--ExecutePreprocessor.timeout={timeout}",
        "--ExecutePreprocessor.allow_errors=False",
        f"--output={destination.stem}",
        f"--output-dir={destination.parent}",
        str(source),
    ]
    with log.open("w", encoding="utf-8") as stream:
        completed = subprocess.run(
            command, cwd=source.parent, env=env,
            stdout=stream, stderr=subprocess.STDOUT, check=False,
        )
    if completed.returncode:
        raise RuntimeError(f"Execution failed ({completed.returncode}): {source.name}. See {log}")
    if not destination.is_file():
        raise RuntimeError(f"Executed notebook was not created: {destination}. See {log}")
    return validate_execution(destination)


def check_kernel(temp: Path, kernel: str, env: dict[str, str]) -> None:
    """Run a tiny notebook to verify Jupyter launches the intended Python."""
    source = temp / "kernel_check.ipynb"
    code = [
        "import os, sys\n",
        f"assert os.path.samefile(sys.executable, {sys.executable!r})\n",
        "print(sys.executable)\n",
    ]
    notebook = {
        "cells": [{"cell_type": "code", "id": "kernel-check", "metadata": {},
                   "source": code, "execution_count": None, "outputs": []}],
        "metadata": {"kernelspec": {"display_name": "pipeline", "language": "python", "name": kernel}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    source.write_text(json.dumps(notebook), encoding="utf-8")
    try:
        run_notebook(source, temp / "executed" / source.name, temp / "kernel_check.log",
                     kernel, env, 120)
    except RuntimeError:
        # The temporary directory will be removed, so include diagnostic output.
        log = temp / "kernel_check.log"
        if log.is_file():
            print(log.read_text(encoding="utf-8", errors="replace"), file=sys.stderr)
        raise
    print("Kernel execution and interpreter verification: PASSED", flush=True)


def write_summary(path: Path, summary: dict) -> None:
    path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def run_pipeline(root: Path, paths: list[Path], kernel: str, env: dict[str, str],
                 timeout: int) -> None:
    require_clean_outputs(root)
    raw = root / "data/raw" / RAW_FILENAME
    source_hashes = {path: sha256(path) for path in paths}
    raw_hash = sha256(raw)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = root / "artifacts" / "pipeline_runs" / f"{stamp}-{uuid.uuid4().hex[:8]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    summary_path = run_dir / "run_summary.json"
    summary = {
        "status": "running", "project_root": str(root), "python": sys.executable,
        "raw_sha256": raw_hash,
        "notebook_source_sha256": {path.name: digest for path, digest in source_hashes.items()},
        "stages": [],
    }
    print(f"Run directory: {run_dir}", flush=True)
    write_summary(summary_path, summary)
    started = perf_counter()
    try:
        for index, source in enumerate(paths, start=1):
            print(f"[{index}/{len(paths)}] Executing {source.name}", flush=True)
            stage_start = perf_counter()
            record = {"notebook": source.name, "status": "running"}
            summary["stages"].append(record)
            write_summary(summary_path, summary)
            try:
                count = run_notebook(
                    source, run_dir / "notebooks" / source.name,
                    run_dir / "logs" / (source.stem + ".log"), kernel, env, timeout,
                )
                if sha256(source) != source_hashes[source]:
                    raise RuntimeError(f"Source notebook changed during execution: {source.name}")
                record.update(status="passed", executed_code_cells=count)
            except BaseException as error:
                record.update(status="failed", error=str(error))
                raise
            finally:
                record["elapsed_seconds"] = round(perf_counter() - stage_start, 3)
                write_summary(summary_path, summary)
            print(f"  PASSED: {count} code cells ({record['elapsed_seconds']:.1f}s)", flush=True)
        if sha256(raw) != raw_hash:
            raise RuntimeError("Original raw dataset changed during execution.")
        for source, digest in source_hashes.items():
            if sha256(source) != digest:
                raise RuntimeError(f"Source notebook changed: {source.name}")
        summary["status"] = "passed"
    except BaseException as error:
        summary.update(status="failed", error=str(error))
        raise
    finally:
        summary["elapsed_seconds"] = round(perf_counter() - started, 3)
        write_summary(summary_path, summary)
        print(f"Execution summary: {summary_path}", flush=True)
    print("All seven notebooks executed successfully.", flush=True)
    print("Analytical equivalence still requires validate_outputs.py.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True,
                        help="Explicit target project directory (prefer a clean worktree)")
    parser.add_argument("--timeout", type=int, default=3600, help="Per-cell timeout in seconds")
    parser.add_argument("--check-only", action="store_true",
                        help="Check project inputs and execute a temporary kernel smoke test only")
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    try:
        root = args.project_root.resolve()
        paths = preflight(root)
        if not args.check_only:
            require_clean_outputs(root)
        with tempfile.TemporaryDirectory(prefix="nyc-pipeline-kernel-") as directory:
            temp = Path(directory)
            kernel, env = create_kernel(temp)
            check_kernel(temp, kernel, env)
            if args.check_only:
                print("Pipeline preflight: PASSED (no analytical notebooks executed).", flush=True)
            else:
                run_pipeline(root, paths, kernel, env, args.timeout)
        return 0
    except (Exception, KeyboardInterrupt) as error:
        print(f"Pipeline stopped: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
