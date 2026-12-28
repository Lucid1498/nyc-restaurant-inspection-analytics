# NYC Restaurant Inspection Analytics

A reproducible data science project analyzing restaurant inspection outcomes, historical compliance patterns, and predictive indicators of subsequent inspection risk across New York City.

The project combines data acquisition, data validation, exploratory analysis, chronological feature engineering, regression, classification, and model interpretation within a modular Python analytical pipeline.

## Project Overview

Restaurant inspection records provide valuable information about historical food safety violations, compliance behavior, and inspection outcomes. However, these records are reported at the violation level, meaning that a single inspection may appear across multiple dataset rows.

This project reconstructs individual inspection events and restaurant-level histories before investigating whether previously observed information can support predictions of subsequent inspection outcomes.

The primary objectives are to:

- Evaluate restaurant inspection patterns across boroughs, cuisines, and historical periods.
- Identify prevalent and recurring violations and historical compliance characteristics.
- Reconstruct inspection-level observations from violation-level records.
- Develop historical predictors using only information available before subsequent inspection outcomes.
- Estimate subsequent inspection scores through regression.
- Classify the likelihood of unfavorable inspection outcomes.
- Evaluate predictive performance against meaningful historical and statistical baselines.
- Establish a modular, tested, and reproducible analytical workflow.

## Dataset

The analysis uses the **DOHMH New York City Restaurant Inspection Results** dataset published through NYC Open Data.

**Data source:** [NYC Open Data — Restaurant Inspection Results](https://data.cityofnewyork.us/Health/DOHMH-New-York-City-Restaurant-Inspection-Results/43nn-pn8j)

| Attribute | Description |
|---|---|
| Data provider | NYC Department of Health and Mental Hygiene |
| Dataset identifier | `43nn-pn8j` |
| Reference snapshot | October 22, 2025 |
| Raw records | 290,666 |
| Original variables | 27 |
| Raw CSV size | 155.48 MB |
| Unique restaurant identifiers | 30,520 |
| Data acquisition | Historical CSV and Socrata API support |

The historical CSV snapshot is excluded from the repository because of its file size. The data acquisition module also supports retrieval from the live NYC Open Data API.

Because the source dataset is updated over time, retrieving the latest records may produce different analytical results.

### Analytical Dataset Construction

The original records were validated, cleaned, and reconstructed into distinct analytical populations.

| Analytical population | Observations |
|---|---:|
| Original raw records | 290,666 |
| Cleaned violation records | 286,780 |
| Reconstructed inspection events | 91,822 |
| Restaurants with inspection histories | 26,640 |
| Historical prediction candidates | 56,352 |
| Eligible modeling observations | 44,002 |

![Analytical dataset granularity](figures/03_data_preparation/analytical_dataset_granularity.png)

Reconstructing individual inspection events prevents inspections containing multiple documented violations from receiving disproportionate weight in inspection-level analysis.

## Analytical Workflow

The project follows a seven-stage modular analytical workflow.

| Stage | Description |
|---|---|
| 1. Data acquisition and preparation | Source ingestion, profiling, validation, cleaning, and inspection reconstruction |
| 2. Exploratory data analysis | Geographic, temporal, cuisine, violation, and historical compliance patterns |
| 3. Historical feature engineering | Chronological restaurant histories and prediction candidate construction |
| 4. Target definition and modeling preparation | Eligibility filtering, predictive targets, temporal partitioning, and preprocessing |
| 5. Regression modeling | Inspection score estimation, model comparison, and error analysis |
| 6. Classification modeling | Unfavorable outcome classification, threshold selection, and performance evaluation |
| 7. Model interpretation and conclusions | Feature importance, baseline comparisons, limitations, and consolidated findings |

Each analytical stage is implemented in a dedicated Jupyter notebook, supported by reusable Python modules and validated intermediate checkpoints.

## Exploratory Data Analysis

The exploratory analysis examines inspection characteristics across multiple analytical dimensions:

- Inspection score and grade distributions.
- Borough-level restaurant and compliance patterns.
- Cuisine-level inspection outcomes.
- Historical inspection activity and temporal trends.
- Critical and noncritical violation prevalence.
- Recurring violation codes.
- Historical inspection score changes and grade transitions.
- Relationships between inspection characteristics and subsequent outcomes.

### Selected Descriptive Findings

| Inspection-level indicator | Value |
|---|---:|
| Mean observed inspection score | 17.54 points |
| Median observed inspection score | 12.00 points |
| Events with documented critical violations | 77.77% |
| Restaurants with inspection histories | 26,640 |

### Borough-Level Compliance Patterns

![Borough compliance comparison](figures/04_exploratory_analysis/borough_compliance_comparison.png)

### Recurring Violations

![Recurring violation codes](figures/04_exploratory_analysis/recurring_violation_codes.png)

These comparisons are descriptive and should not be interpreted as evidence that geographic location or cuisine independently causes differences in inspection outcomes.

Additional tables and visualizations are available in the [exploratory analysis results](results/04_exploratory_analysis/) and [exploratory analysis figures](figures/04_exploratory_analysis/).

## Historical Feature Engineering

The predictive modeling framework uses restaurant inspection histories available before the subsequent target inspection.

A total of **52 historical predictors** were constructed, covering:

| Feature group | Representative information |
|---|---|
| Historical inspection activity | Inspection counts, historical coverage, and inspection frequency |
| Historical scores | Previous, latest, mean, median, and recent inspection scores |
| Score variability | Historical score variation, ranges, and changes |
| Historical violations | Violation counts, critical violations, and violation prevalence |
| Violation recurrence | Previously observed and recurring violation codes |
| Temporal characteristics | Historical reference month, quarter, and weekday |
| Historical categorical characteristics | Borough, cuisine, and previous inspection type |

Historical features are cumulative and restaurant-specific. Subsequent inspection outcomes are used for target construction rather than predictor generation.

Numerical predictors are processed using median imputation with missingness indicators. Categorical predictors use missing-category imputation and one-hot encoding.

Preprocessing is fitted using the applicable model-fitting partition rather than the entire dataset.

## Predictive Modeling Framework

### Prediction Targets

The project investigates two complementary prediction tasks.

| Task | Target definition |
|---|---|
| Regression | Numerical score of the subsequent eligible inspection |
| Classification | Whether the subsequent eligible inspection score is at least 14 points |

The classification threshold defining an unfavorable outcome is an analytical score-based definition, rather than a prediction of the officially recorded restaurant letter grade.

Predictive targets are restricted to eligible cycle initial inspections and cycle re-inspections.

### Chronological Evaluation

The modeling framework uses fixed chronological cutoffs rather than random train-test splitting.

| Partition | Observations |
|---|---:|
| Training | 30,784 |
| Validation | 6,464 |
| Test | 6,559 |
| Boundary exclusions | 195 |
| Total eligible observations | 44,002 |

- Validation cutoff: January 15, 2025.
- Test cutoff: June 12, 2025.
- Retained eligible population: 99.56%.

Historical information may be carried forward to an evaluation boundary when a restaurant's historical reference date precedes the applicable prediction date.

The partitioning process enforces chronological integrity, distinct target inspection membership, and model availability constraints.

Prediction timing information and realized forecast horizons are excluded from the model predictors.

![Chronological partition coverage](figures/05_feature_engineering/modeling_preparation/chronological_partition_coverage.png)

## Regression Modeling

Regression models estimate subsequent eligible inspection scores.

The evaluated methods include:

- Median baseline.
- Historical score baseline.
- Historical inspection-type median baseline.
- Linear regression.
- Ridge regression.
- Random forest regression.
- Histogram gradient boosting regression.

Model selection prioritizes validation mean absolute error (MAE), while RMSE and R² provide additional performance measures.

### Chronological Test Performance

| Method | MAE | RMSE | R² |
|---|---:|---:|---:|
| Median baseline | 9.716 | 16.146 | -0.216 |
| Historical score baseline | 12.577 | 18.073 | -0.524 |
| Historical inspection-type median baseline | 9.632 | 15.918 | -0.182 |
| Ridge Regression — Tuned 2 | 9.222 | 13.972 | 0.089 |

The **historical inspection-type median baseline** achieved the lowest validation MAE and was therefore retained as the overall selected prediction method.

Ridge Regression was the strongest learned regression model selected through validation and produced better error metrics on the held-out chronological test partition.

However, the overall prediction method was not retrospectively changed based on test performance.

The selected baseline reduced test MAE by approximately:

- **0.86%** relative to the unconditional median baseline.
- **23.41%** relative to the historical score baseline.

The regression results demonstrate the importance of evaluating machine learning models against credible historical baselines rather than assuming that greater model complexity guarantees superior performance.

[Detailed regression test results](results/06_regression/regression_test_performance.csv)

## Classification Modeling

Classification models estimate the probability of a subsequent unfavorable inspection outcome, defined as an eligible inspection score of at least 14 points.

The evaluation includes statistical and historical reference baselines, logistic regression, random forest classification, and histogram gradient boosting classification.

Model and decision-threshold selection are performed using validation data.

### Selected Classifier

- **Model:** Logistic Regression — Tuned 1
- **Decision threshold:** 0.25
- **Chronological test observations:** 6,559
- **Test positive-class prevalence:** 41.27%

### Chronological Test Performance

| Metric | Value |
|---|---:|
| Accuracy | 0.574 |
| Balanced accuracy | 0.608 |
| Precision | 0.490 |
| Recall | 0.805 |
| F1-score | 0.609 |
| ROC-AUC | 0.686 |
| Average precision | 0.607 |
| Brier score | 0.222 |

### F1-Score Comparison

| Method | Test F1-score |
|---|---:|
| Majority class baseline | 0.000 |
| Historical score baseline | 0.489 |
| Always-unfavorable baseline | 0.584 |
| Historical inspection-type prevalence baseline | 0.099 |
| Logistic Regression — Tuned 1 | 0.609 |

The selected classifier identified approximately **80.5% of observed unfavorable outcomes**, while maintaining moderate precision.

The validation-selected probability threshold favors detection of unfavorable outcomes at the expense of additional false positives.

Its discrimination and baseline-relative performance indicate useful but limited predictive signal, rather than operationally validated risk prediction.

### Classification Confusion Matrix

![Classification test confusion matrix](figures/07_classification/classification_test_confusion_matrix.png)

[Detailed classification test results](results/07_classification/classification_test_performance.csv)

## Model Interpretation

The strongest validation-selected learned regression and classification models are examined through native model interpretation, individual permutation importance, grouped permutation importance, and cross-model feature comparisons.

The historical number of observed inspection dates was the leading individual predictor for both learned models.

Leading feature groups differed between tasks:

- Historical violation characteristics for regression.
- Historical categorical characteristics for classification.

![Historical feature group importance](figures/08_model_interpretation/historical_feature_group_importance.png)

Feature importance represents model-dependent predictive contribution and should not be interpreted as a causal effect.

## Key Findings

- Inspection reconstruction is essential when analyzing datasets containing multiple violation records per inspection.
- Historical inspection activity, scores, violations, and categorical characteristics provide measurable predictive information.
- Historical statistical baselines remain competitive with learned regression models.
- Logistic regression provides moderate discrimination for unfavorable inspection outcomes and improves F1-score relative to the evaluated classification baselines.
- Threshold selection materially affects the balance between detecting unfavorable outcomes and generating false positives.
- Chronological evaluation provides a more appropriate assessment of subsequent inspection prediction than random observation splitting.

## Limitations

The findings should be interpreted within the following limitations:

- The source dataset represents a historical snapshot of inspection records rather than a complete longitudinal census of all restaurant activity.
- Recorded inspection histories may be incomplete, and restaurant characteristics may change over time.
- Inspection outcomes can depend on unobserved operational conditions and other external factors.
- Approximately 87.85% of chronological test predictions use carried-forward historical information.
- Median historical information age is 322 days, with a median realized forecast horizon of 62 days.
- Regression performance indicates limited ability to explain inspection score variation.
- Classification performance involves a trade-off between unfavorable outcome detection and false-positive frequency.
- Predictive associations and feature importance do not establish causal relationships.
- The retrospective evaluation was conducted on the same historical dataset used during methodological development and refinement, rather than an independent external validation dataset.
- The models have not been independently validated, calibrated, or deployed for operational inspection prioritization.

The project is intended as a retrospective analytical and predictive assessment, not an operational public health decision system.

## Repository Structure

```text
nyc-restaurant-inspection-analytics/
├── data/
│   ├── raw/
│   └── processed/
├── docs/
├── notebooks/
│   ├── 01_data_acquisition_and_preparation.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_historical_feature_engineering.ipynb
│   ├── 04_target_definition_and_modeling_preparation.ipynb
│   ├── 05_regression_modeling.ipynb
│   ├── 06_classification_modeling.ipynb
│   ├── 07_model_interpretation_and_conclusions.ipynb
│   └── archive/
├── src/
├── scripts/
│   ├── run_pipeline.py
│   └── validate_outputs.py
├── tests/
├── results/
├── figures/
├── .gitignore
├── pytest.ini
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

| Directory | Purpose |
|---|---|
| `data/` | Local raw datasets and processed checkpoints |
| `docs/` | Supporting project documentation |
| `notebooks/` | Sequential modular analytical workflow |
| `notebooks/archive/` | Historical consolidated analysis |
| `src/` | Reusable Python analytical modules |
| `scripts/` | Automated execution and output validation |
| `tests/` | Automated analytical and engineering tests |
| `results/` | Consolidated analytical reports |
| `figures/` | Generated analytical visualizations |

Fitted model artifacts are generated locally under `artifacts/models/` and excluded from version control.

## Technical Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.12 |
| Data processing | pandas, NumPy, PyArrow |
| Statistical analysis | SciPy |
| Visualization | Matplotlib, Seaborn |
| Machine learning | scikit-learn |
| Data acquisition | Requests, Socrata API |
| Interactive analysis | Jupyter Notebook, IPython |
| Model persistence | Joblib |
| Automated testing | pytest |
| Automated notebook execution | nbconvert |
| Development environment | VS Code |
| Version control | Git, GitHub |

## Installation

Clone the repository:

```bash
git clone https://github.com/Lucid1498/nyc-restaurant-inspection-analytics.git

cd nyc-restaurant-inspection-analytics
```

Create a Python virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

Install the project and development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

## Data Acquisition and Reproduction

Place the historical CSV snapshot at:

```text
data/raw/DOHMH_New_York_City_Restaurant_Inspection_Results_20251022.csv
```

The exact dataset used for the published analysis has the following SHA-256 fingerprint:

```text
21DA5FE2BC2BDA26EB01221D18EABBBD3D1BA3C28A14A6517A8C24D03B93FD28
```

The live dataset is also accessible through the Socrata API using the data acquisition module:

```python
from src.data_acquisition import fetch_api_data

data = fetch_api_data(max_rows=1000)
```

A current API retrieval is not guaranteed to reproduce the original historical snapshot. Exact replication requires the reference CSV or an independently verified identical copy.

### Notebook Execution

The seven numbered notebooks should be executed sequentially using the project environment.

Each notebook loads or generates the checkpoints required by subsequent analytical stages.

The archived consolidated notebook is retained for historical reference and is not part of the modular execution pipeline.

### Automated Pipeline

The pipeline execution script supports sequential notebook execution using the invoking Python environment.

```powershell
python scripts/run_pipeline.py --help
```

Validate a designated reproduction workspace before executing the pipeline:

```powershell
python scripts/run_pipeline.py --project-root "$reproRoot" --check-only
```

Execute the complete pipeline:

```powershell
python scripts/run_pipeline.py --project-root "$reproRoot"
```

Here, `$reproRoot` must be set to the path of a prepared reproduction workspace containing the project source files and historical dataset.

Full execution requires a clean output workspace. A disposable worktree or project copy should be used to avoid overwriting the published reference reports and figures.

## Testing and Reproducibility Validation

Run the automated test suite from the project root:

```bash
python -m pytest -q
```

The testing framework covers:

- Data validation and cleaning.
- Inspection reconstruction.
- Historical feature engineering.
- Temporal integrity and future-information exclusion.
- Predictive target preparation.
- Regression and classification utilities.
- Model interpretation.
- Checkpoint and dependency integrity.
- Repository structure.

The complete modular workflow was independently executed in an isolated workspace using the same historical dataset and Python environment.

### Verified Reproduction Results

| Validation component | Result |
|---|---:|
| Automated tests passed | 70 |
| Analytical notebooks executed | 7 |
| CSV reports reproduced | 140 |
| JSON reports reproduced | 3 |
| Markdown reports reproduced | 1 |
| PNG figures reproduced | 51 |
| Processed dataset checkpoints reproduced | 16 |
| Fitted model pipelines reproduced | 2 |
| Analytical equivalence checks passed | 231 |
| Failed analytical equivalence checks | 0 |

The output validation script compares a regenerated workspace against a trusted reference workspace containing the corresponding analytical outputs, processed checkpoints, metadata, and fitted model artifacts.

```powershell
python scripts/validate_outputs.py `
    --reference-root "$projectRoot" `
    --candidate-root "$reproRoot"
```

The validator checks output inventories, analytical table values, rendered figure pixels, checkpoint integrity, dependency hashes, and fitted-model predictions.

Numerical comparisons use controlled floating-point tolerances where applicable. Model fitting durations are excluded from analytical equivalence requirements because runtime may vary between executions.

## Results and Documentation

The repository contains detailed analytical reports organized by workflow stage.

- [Consolidated analytical findings](results/09_project_summary/consolidated_analytical_findings.md)
- [Project dataset summary](results/09_project_summary/project_dataset_summary.csv)
- [Model performance summary](results/09_project_summary/project_model_performance_summary.csv)
- [Project baseline comparisons](results/09_project_summary/project_baseline_comparison.csv)
- [Prediction timing summary](results/09_project_summary/project_prediction_timing_summary.csv)
- [Historical feature group summary](results/09_project_summary/project_historical_feature_group_summary.csv)
- [Data dictionary](docs/data_dictionary.md)
- [Analytical methodology](docs/methodology.md)
- [Reproducibility guide](docs/reproducibility.md)
- [Complete analytical results](results/)
- [Complete visualization collection](figures/)

## Conclusion

This project establishes a complete and reproducible analytical workflow for investigating historical restaurant inspection patterns and evaluating predictions of subsequent inspection outcomes.

The findings demonstrate that historical inspection information contains measurable predictive signal, while also highlighting the competitiveness of simple historical baselines, the limitations of score prediction, and the importance of chronological evaluation.

The modular architecture, automated tests, validated checkpoints, and reproducibility tools support transparent analytical development and further methodological extension.