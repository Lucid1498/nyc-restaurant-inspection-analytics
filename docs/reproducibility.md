# Reproducibility Guide

## 1. Purpose

This guide describes the requirements and procedures for reproducing the NYC Restaurant Inspection Analytics workflow.

The project distinguishes between:

- Re-executing the analytical pipeline.
- Reproducing published analytical outputs.
- Establishing analytical equivalence against a trusted reference workspace.

Successful notebook execution alone does not establish analytical equivalence.

## 2. Reference Environment

The reference workflow was developed and validated using the following environment.

| Attribute | Reference configuration |
|---|---|
| Operating system | Windows |
| Python version | 3.12.2 |
| Development environment | VS Code |
| Interactive execution | Jupyter and ipykernel |
| Automated testing | pytest |
| Automated notebook execution | nbconvert |
| DataFrame storage | Parquet |
| Fitted model storage | Joblib |
| Random state | 42 |

Version-pinned analytical dependencies are specified in `requirements.txt`.

Additional testing and automated execution dependencies are specified in `requirements-dev.txt`.

The reference environment should be reproduced as closely as possible when verifying exact analytical equivalence.

Cross-platform execution may introduce differences in numerical calculations, rendering, dependency versions, fonts, and runtime characteristics.

## 3. Repository Setup

Clone the repository:

```bash
git clone https://github.com/Lucid1498/nyc-restaurant-inspection-analytics.git
cd nyc-restaurant-inspection-analytics
```

Create a dedicated virtual environment:

```bash
python -m venv .venv
```

Activate the virtual environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install analytical and development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Verify the active Python interpreter and dependency compatibility:

```bash
python --version
python -c "import sys; print(sys.executable)"
python -m pip check
```

The interpreter should correspond to the activated project virtual environment.

## 4. Historical Dataset Requirements

Exact reproduction of the published analytical findings requires the historical CSV snapshot used during project development.

Expected file location:

```text
data/raw/DOHMH_New_York_City_Restaurant_Inspection_Results_20251022.csv
```

### 4.1 Reference Dataset Properties

| Property | Expected value |
|---|---|
| Snapshot date | October 22, 2025 |
| File size | 155,482,203 bytes |
| Raw observations | 290,666 |
| Raw columns | 27 |
| Dataset identifier | 43nn-pn8j |

Expected SHA-256 fingerprint:

```text
21DA5FE2BC2BDA26EB01221D18EABBBD3D1BA3C28A14A6517A8C24D03B93FD28
```

Verify the fingerprint in Windows PowerShell:

```powershell
Get-FileHash `
    data/raw/DOHMH_New_York_City_Restaurant_Inspection_Results_20251022.csv `
    -Algorithm SHA256
```

On Linux:

```bash
sha256sum data/raw/DOHMH_New_York_City_Restaurant_Inspection_Results_20251022.csv
```

On macOS:

```bash
shasum -a 256 data/raw/DOHMH_New_York_City_Restaurant_Inspection_Results_20251022.csv
```

The computed fingerprint must match the reference fingerprint for exact snapshot reproduction.

### 4.2 Live Dataset Retrieval

The live dataset is publicly accessible through NYC Open Data.

Source: [NYC Restaurant Inspection Results](https://data.cityofnewyork.us/Health/DOHMH-New-York-City-Restaurant-Inspection-Results/43nn-pn8j)

API endpoint:

```text
https://data.cityofnewyork.us/resource/43nn-pn8j.json
```

The data acquisition module provides optional paginated API retrieval:

```python
from src.data_acquisition import fetch_api_data

data = fetch_api_data(max_rows=1000)
```

The live API is also used for a connectivity demonstration in the acquisition workflow.

Network availability may therefore be required when executing that demonstration.

Current API records may differ from the historical snapshot.

The exact historical CSV is not distributed within this repository, and availability of an identical external copy is not guaranteed.

A newly retrieved dataset should be treated as a separate analytical input rather than silently substituted for the published reference snapshot.

## 5. Modular Notebook Workflow

The seven active notebooks must be executed sequentially.

| Order | Notebook | Main output |
|---|---|---|
| 1 | `01_data_acquisition_and_preparation.ipynb` | Cleaned records and inspection reconstruction |
| 2 | `02_exploratory_data_analysis.ipynb` | Descriptive reports and figures |
| 3 | `03_historical_feature_engineering.ipynb` | Historical predictors and candidate observations |
| 4 | `04_target_definition_and_modeling_preparation.ipynb` | Eligible targets and chronological partitions |
| 5 | `05_regression_modeling.ipynb` | Regression reports, predictions, and fitted pipeline |
| 6 | `06_classification_modeling.ipynb` | Classification reports, predictions, and fitted pipeline |
| 7 | `07_model_interpretation_and_conclusions.ipynb` | Interpretation and consolidated findings |

Intermediate datasets are persisted as local checkpoints.

Independent notebooks can load validated upstream checkpoints without requiring earlier notebook kernels to remain active.

The archived consolidated notebook is not required to execute the modular pipeline.

## 6. Checkpoint Management

Processed DataFrame checkpoints are stored under:

```text
data/processed/
```

Fitted learned model pipelines are stored under:

```text
artifacts/models/
```

Each generated checkpoint has an associated JSON metadata manifest.

The manifest records:

- Artifact path and type.
- File size.
- SHA-256 fingerprint.
- Metadata schema version.
- Artifact-specific schema information.
- Upstream dependency paths and fingerprints.

Checkpoint loading validates artifact contents and recorded dependencies.

If a required upstream dataset or source dependency changes, dependent checkpoints may become invalid.

The appropriate upstream analytical stage should be rerun to regenerate its dependent artifacts.

Checkpoint metadata must not be manually altered merely to bypass failed integrity checks.

Even semantically equivalent source files with different line endings can have different SHA-256 fingerprints.

A dependency mismatch should therefore be investigated before continuing.

## 7. Automated Tests

The test suite is located in `tests/`.

Run all automated tests:

```bash
python -m pytest -q
```

The reference implementation produced:

```text
70 passed
```

A non-failing scikit-learn warning may appear in the intentional single-class classification test.

Test coverage includes:

- Repository structure.
- Data validation.
- Data preparation.
- Inspection reconstruction.
- Historical feature engineering.
- Temporal integrity.
- Future-information exclusion.
- Modeling preparation.
- Regression utilities.
- Classification utilities.
- Model interpretation.
- Checkpoint validation.

Passing unit tests does not independently establish that the complete historical analysis has been reproduced.

Full pipeline execution and analytical equivalence validation provide additional verification.

## 8. Protecting Reference Outputs

The repository contains published CSV reports, JSON configuration files, Markdown findings, and PNG figures.

These outputs should not be overwritten unnecessarily.

The automated pipeline refuses full execution when existing output files are found in:

```text
results/
figures/
data/processed/
artifacts/models/
```

Directory-preserving `.gitkeep` files are permitted.

The script does not delete existing output files.

A disposable worktree or separate project copy should be prepared before executing the complete workflow.

## 9. Preparing an Isolated Reproduction Workspace

The following Windows PowerShell example creates an isolated Git worktree using the currently checked-out commit.

Run these commands from the root of the original repository.

Before proceeding, confirm that the desired source commit has been checked out:

```powershell
git status
git --no-pager log --oneline -1
```

Use a clean working tree so the worktree reflects committed source files.

### 9.1 Define Workspace Paths

```powershell
$projectRoot = (Get-Location).Path

$reproRoot = Join-Path `
    (Split-Path $projectRoot -Parent) `
    "nyc-restaurant-inspection-reproduction"
```

Ensure the new destination does not already exist:

```powershell
if (Test-Path $reproRoot) {
    throw "Reproduction workspace already exists. Choose a new path."
}
```

### 9.2 Create the Isolated Worktree

```powershell
git worktree add --detach "$reproRoot" HEAD

if ($LASTEXITCODE -ne 0) {
    throw "Worktree creation failed."
}
```

The isolated worktree contains the committed source modules, notebooks, scripts, and tracked analytical outputs.

Untracked raw and processed datasets are not automatically copied.

### 9.3 Copy the Reference Dataset

```powershell
$rawFile = "DOHMH_New_York_City_Restaurant_Inspection_Results_20251022.csv"

Copy-Item `
    -LiteralPath "$projectRoot\data\raw\$rawFile" `
    -Destination "$reproRoot\data\raw\$rawFile"
```

Verify that both dataset copies are identical:

```powershell
$originalHash = (
    Get-FileHash "$projectRoot\data\raw\$rawFile"
).Hash

$copiedHash = (
    Get-FileHash "$reproRoot\data\raw\$rawFile"
).Hash

if ($originalHash -ne $copiedHash) {
    throw "Raw dataset copies differ."
}

if ($copiedHash -ne "21DA5FE2BC2BDA26EB01221D18EABBBD3D1BA3C28A14A6517A8C24D03B93FD28") {
    throw "Dataset does not match the reference historical snapshot."
}
```

### 9.4 Preserve the Tracked Reference Outputs

Move the copied results and figures into a separate archive inside the isolated workspace.

These commands must target the newly created reproduction workspace, not the original repository.

```powershell
$archiveDir = Join-Path `
    $reproRoot `
    "artifacts\pre_run_reference_outputs"

if (
    $reproRoot -eq $projectRoot -or
    (Test-Path $archiveDir)
) {
    throw "Invalid reproduction archive configuration."
}

New-Item -ItemType Directory -Path $archiveDir

Move-Item `
    -LiteralPath "$reproRoot\results" `
    -Destination $archiveDir `
    -ErrorAction Stop

Move-Item `
    -LiteralPath "$reproRoot\figures" `
    -Destination $archiveDir `
    -ErrorAction Stop

New-Item -ItemType Directory `
    -Path "$reproRoot\results", "$reproRoot\figures"
```

The tracked analytical outputs remain preserved in both the original repository and the isolated workspace archive.

Verify the reproduction output directories:

```powershell
(Get-ChildItem "$reproRoot\results" -Recurse -File).Count

(Get-ChildItem "$reproRoot\figures" -Recurse -File).Count

(Get-ChildItem "$reproRoot\data\processed" -Filter *.parquet -File).Count

Test-Path "$reproRoot\artifacts\models"
```

For a new isolated workspace, expected results are:

```text
0
0
0
False
```

The isolated worktree intentionally contains changes and regenerated outputs during reproduction.

Do not stage or publish those temporary workspace changes.

## 10. Automated Pipeline Execution

The pipeline execution script is located at:

```text
scripts/run_pipeline.py
```

The script automatically:

1. Validates required analytical inputs.
2. Verifies notebook availability.
3. Checks required notebook execution dependencies.
4. Creates a temporary kernelspec tied to the invoking Python interpreter.
5. Performs a kernel execution smoke test.
6. Executes each analytical notebook sequentially.
7. Verifies executed code cells and execution errors.
8. Records execution logs and stage durations.
9. Checks that source notebook bytes and raw dataset contents remain unchanged.

### 10.1 Pipeline Preflight

From the original repository, with its environment activated:

```powershell
python scripts/run_pipeline.py `
    --project-root "$reproRoot" `
    --check-only
```

Expected completion message:

```text
Pipeline preflight: PASSED (no analytical notebooks executed).
```

Preflight does not reproduce analytical outputs.

### 10.2 Full Execution

Execute the seven-stage workflow:

```powershell
python scripts/run_pipeline.py `
    --project-root "$reproRoot"
```

If an individual notebook cell requires additional execution time:

```powershell
python scripts/run_pipeline.py `
    --project-root "$reproRoot" `
    --timeout 7200
```

The timeout applies to individual notebook cells.

The reference execution required approximately 17 minutes and 37 seconds in its original environment.

Regression and classification fitting were the longest-running stages.

Execution times will vary with available computational resources.

### 10.3 Execution Deliverables

Every automated pipeline execution creates a unique run directory under:

```text
artifacts/pipeline_runs/<run-id>/
```

The directory contains:

```text
<run-id>/
├── notebooks/
├── logs/
└── run_summary.json
```

Executed notebooks are retained separately from the committed notebook inputs.

The run summary records stage execution status, elapsed time, code-cell counts, and source fingerprints.

If execution fails, examine the corresponding notebook log and run summary.

Do not rerun the complete pipeline against partially generated outputs without preparing another clean isolated workspace or safely relocating the incomplete outputs.

## 11. Analytical Equivalence Validation

The output validation script is located at:

```text
scripts/validate_outputs.py
```

Validation requires two separate workspaces:

1. A trusted reference workspace with complete analytical reports, figures, processed DataFrames, fitted models, and validated metadata.
2. A regenerated candidate workspace containing the successful pipeline execution.

Both workspaces must contain identical historical raw dataset contents.

### 11.1 Reference Workspace Requirements

A newly cloned repository does not contain the locally generated processed datasets or fitted models required for full equivalence validation.

The original project workspace can be used as the reference only if all required checkpoint artifacts and metadata are available and valid.

If the original local artifacts are unavailable, a complete initial execution can establish a new local reference workspace.

A second isolated execution can then be compared against that reference.

However, agreement between two newly regenerated workspaces does not independently prove exact equivalence to every originally published artifact. Published tracked CSV reports, JSON reports, and figures may be examined separately for that purpose.

### 11.2 Reference Validation Preflight

When the original project workspace contains the trusted generated artifacts:

```powershell
python scripts/validate_outputs.py `
    --reference-root "$projectRoot" `
    --candidate-root "$reproRoot" `
    --check-only
```

This verifies the reference inventories, raw dataset equivalence, and reference checkpoint integrity.

It does not require completed candidate outputs.

### 11.3 Full Analytical Validation

Following successful candidate pipeline execution:

```powershell
python scripts/validate_outputs.py `
    --reference-root "$projectRoot" `
    --candidate-root "$reproRoot"
```

The validator compares:

- Output file inventories.
- CSV schemas and values.
- JSON configuration and analytical values.
- Markdown report contents.
- Rendered PNG dimensions and pixels.
- Parquet schemas and DataFrame values.
- Checkpoint manifest details.
- Artifact and dependency integrity.
- Fitted-model prediction equivalence.

The latest candidate execution summary must report a successful seven-stage run.

Validation results are written to:

```text
artifacts/pipeline_runs/<run-id>/validation_report.json
```

The reference workspace is treated as read-only during validation.

Only trusted locally generated model artifacts should be used because Joblib deserialization is not safe for untrusted files.

## 12. Analytical Equivalence Criteria

The validator preserves exact comparisons for identifiers, categorical values, structural metadata, and other non-floating-point analytical values.

Floating-point comparisons use:

```text
Relative tolerance: 1e-10
Absolute tolerance: 1e-12
```

PNG equivalence is evaluated using rendered pixel content rather than file-level hashes alone.

Model artifacts are individually integrity-validated and compared through their predictions on the retained chronological test feature matrix.

Checkpoint creation timestamps and dependency hashes may differ between independently generated but valid workspaces.

Each artifact's recorded dependency hashes must nevertheless match its own workspace contents.

### 12.1 Runtime Variation

Model fitting durations are expected to vary between executions.

The validator explicitly permits fitting-duration differences in seven designated regression and classification CSV reports.

Other analytical fields remain subject to their corresponding equivalence criteria.

## 13. Reference Validation Results

The complete modular workflow was executed successfully in an isolated reproduction workspace.

| Output category | Count |
|---|---:|
| Executed analytical notebooks | 7 |
| Executed code cells | 224 |
| CSV reports | 140 |
| JSON reports | 3 |
| Markdown reports | 1 |
| PNG figures | 51 |
| DataFrame checkpoints | 16 |
| Fitted model artifacts | 2 |
| DataFrame metadata manifests | 16 |
| Model metadata manifests | 2 |

The full reference equivalence validation produced:

```text
Passed checks: 231
Failed checks: 0
ANALYTICAL EQUIVALENCE: PASSED
```

All 70 automated tests also passed.

These results demonstrate successful reproduction within the reference dataset and software environment.

They do not guarantee bitwise-identical results across all operating systems, Python environments, hardware configurations, or future dataset releases.

## 14. Troubleshooting

| Issue | Recommended action |
|---|---|
| Missing raw dataset | Place the historical CSV in its expected directory |
| Dataset fingerprint mismatch | Verify the dataset snapshot |
| Incorrect Python interpreter | Activate the intended virtual environment |
| Missing notebook execution dependency | Install `requirements-dev.txt` |
| Missing checkpoint | Execute the required upstream notebook |
| Checkpoint hash mismatch | Investigate changes to the artifact or its dependencies |
| Existing output files | Prepare a new isolated reproduction workspace |
| Notebook execution timeout | Inspect the execution log before increasing the timeout |
| Network/API demonstration failure | Check connectivity to NYC Open Data |
| Figure pixel mismatch | Investigate environment, rendering, fonts, or analytical differences |
| Model fitting-time variation | Review the timing-only validation report |
| Model deserialization failure | Verify artifact trust, environment compatibility, and metadata |

Validation failures should be investigated rather than silently suppressed.

Preserve the trusted reference artifacts and failed reproduction logs until discrepancies have been resolved.

## 15. Version Control and Local Artifacts

The repository tracks:

- Source modules.
- Analytical notebooks.
- Execution and validation scripts.
- Automated tests.
- Analytical reports.
- Visualizations.
- Documentation.
- Environment requirements.

The following generated artifacts remain local:

- Raw historical datasets.
- Processed datasets.
- Checkpoint metadata.
- Fitted model artifacts.
- Virtual environments.
- Temporary pipeline execution logs and archives.

Locally ignored checkpoint files are not recovered automatically if source code is restored through Git.

Important local artifacts should be backed up independently.

## 16. Supporting Resources

- [Project overview](../README.md)
- [Data dictionary](data_dictionary.md)
- [Analytical methodology](methodology.md)
- [Pipeline execution script](../scripts/run_pipeline.py)
- [Analytical validation script](../scripts/validate_outputs.py)
- [Analytical dependencies](../requirements.txt)
- [Development dependencies](../requirements-dev.txt)
- [Automated tests](../tests/)
- [Consolidated analytical findings](../results/09_project_summary/consolidated_analytical_findings.md)