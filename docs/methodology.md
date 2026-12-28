# Analytical Methodology

## 1. Analytical Objective

The project investigates historical restaurant inspection patterns and evaluates the predictive relationship between previously observed inspection histories and subsequent eligible inspection outcomes.

The analytical framework addresses two complementary predictive tasks:

1. Regression: estimation of subsequent inspection scores.
2. Classification: identification of subsequent unfavorable inspection scores.

The project is designed as a retrospective analytical assessment rather than a deployed inspection prioritization system.

## 2. Data Source and Analytical Scope

The analysis uses the DOHMH New York City Restaurant Inspection Results dataset obtained through NYC Open Data.

The reference snapshot is dated October 22, 2025, and contains 290,666 source records across 27 variables.

The same historical dataset is used throughout data preparation, exploratory analysis, predictive modeling, and reproducibility validation.

The data acquisition module supports both historical CSV ingestion and live Socrata API retrieval.

However, the published analytical findings are specific to the reference historical snapshot.

## 3. Data Validation and Cleaning

The initial data validation process investigates:

- Dataset schema and variable completeness.
- Establishment identifier validity.
- Exact duplicate records.
- Inspection date validity.
- Placeholder inspection dates.
- Inspection type availability.
- Numerical score validity.
- Recorded grade availability.
- Geographic coordinate validity.
- Candidate inspection key consistency.

Exact duplicates are removed before structural eligibility checks.

Records with invalid establishment identifiers, unavailable inspection dates, placeholder inspection dates, missing inspection types, or inspection dates later than their associated record dates are excluded from inspection reconstruction.

Invalid numerical scores and geographic attributes are standardized without automatically removing otherwise eligible inspection records.

Missing values are preserved where they represent unavailable information.

### 3.1 Cleaning Reconciliation

| Population | Records |
|---|---:|
| Original source records | 290,666 |
| Exact duplicates removed | 6 |
| Structurally excluded records | 3,880 |
| Cleaned violation-level records | 286,780 |

Cleaning audit tables retain the number of affected records and the remaining population after each transformation.

Excluded inspection records are preserved separately to support transparency and traceability.

## 4. Inspection Reconstruction

The source dataset records multiple violation-level observations for inspections containing multiple documented violations.

Directly analyzing source rows as independent inspections would therefore produce inconsistent inspection weighting.

The project reconstructs inspection events using the candidate key:

```text
camis + inspection_date + inspection_type
```

A stable inspection identifier is generated from the candidate key using SHA-256.

Within each reconstructed inspection group:

- Violation records are counted.
- Distinct violation codes are identified.
- Critical, noncritical, and unknown-criticality violations are counted separately.
- Consistent inspection attributes are retained.
- Conflicting inspection attributes are replaced with missing values.
- Attribute conflict indicators are preserved for auditing.

The reconstruction produces 91,822 inspection events.

The candidate key is an analytical approximation of individual inspection events and is not an official source-provided inspection identifier.

### 4.1 Restaurant-Level Aggregation

Reconstructed inspection events are aggregated into retrospective restaurant-level summaries.

These summaries describe the complete observed inspection history of 26,640 establishments.

Full-history summaries are used for descriptive analysis rather than directly as predictors of earlier inspection outcomes.

### 4.2 Inspection-Day Aggregation

Multiple inspection events can occur for the same establishment on the same calendar date.

To avoid imposing an unsupported chronological order within a day, events are additionally aggregated using:

```text
camis + inspection_date
```

Historical activity, scores, and violations are summarized across all events observed on that date.

Single-event target attributes are invalidated when a subsequent inspection date contains multiple reconstructed events.

This prevents ambiguous same-day outcomes from being treated as uniquely defined predictive targets.

## 5. Exploratory Analysis

Exploratory analysis is performed at the appropriate analytical granularity for each research question.

The main analytical dimensions include:

- Geographic distribution and borough-level compliance.
- Cuisine categories and inspection outcomes.
- Inspection score and recorded grade distributions.
- Inspection activity and temporal trends.
- Critical and noncritical violation patterns.
- Historical violation recurrence.
- Score changes and letter-grade transitions.
- Relationships between inspection characteristics.

Selected temporal analyses use January 1, 2022, as the exploratory analysis start date.

Cuisine-level comparisons apply minimum observation requirements to reduce unstable comparisons based on very small inspection populations.

These restrictions are analysis-specific and do not represent universal exclusions from the complete reconstructed dataset.

Exploratory findings are descriptive. Differences between boroughs, cuisines, and inspection categories may reflect inspection composition, establishment characteristics, reporting processes, and other unobserved factors.

## 6. Historical Feature Engineering

Historical predictors are constructed separately for each establishment.

The historical reference date identifies the latest inspection day included in an observation's information set.

Predictors are calculated using observations available through that reference date.

The finalized predictor allowlist contains 52 variables.

| Feature group | Number of predictors |
|---|---:|
| Historical inspection activity | 9 |
| Historical scores | 15 |
| Historical violations | 18 |
| Historical violation recurrence | 6 |
| Historical categorical characteristics | 3 |
| Historical inspection context | 1 |
| Total | 52 |

### 6.1 Historical Score Features

Score features summarize historical inspection-day mean scores.

Historical score measures include central tendency, variability, minimum and maximum values, latest available scores, previous available scores, and changes between available scores.

Recent score measures use up to three recent scored inspection days.

This construction avoids interpreting missing inspection scores as numerical zeros.

### 6.2 Historical Violation Features

Violation features describe cumulative and recent documented violation activity.

They include:

- Documented violation counts.
- Critical violation counts and rates.
- Inspection-level violation prevalence.
- Recent violation activity.
- Changes between recent and cumulative historical violation measures.

Recent violation measures use up to three historical inspection days.

### 6.3 Violation Recurrence

Violation recurrence is defined using repeated observations of the same violation code across distinct inspection dates.

Multiple occurrences of a violation code on a single date do not independently establish historical recurrence.

Reference-date repeated violations are identified by comparing the reference-date codes with previously observed codes.

### 6.4 Historical Categorical Characteristics

Categorical predictors include historical borough, historical cuisine, and reference-date inspection type.

The target inspection type is excluded from the predictor set because it represents future inspection information.

## 7. Predictive Observation Construction

Historical predictor observations are matched to the next observed inspection date for the same establishment.

The resulting predictive observation represents:

```text
Historical information --> Subsequent inspection outcome
```

The initial historical prediction candidate population contains 56,352 observations.

Predictive observations are retained only when:

1. The subsequent inspection date is strictly later than the reference date.
2. The subsequent inspection day contains exactly one reconstructed inspection event.
3. The subsequent inspection identifier is available.
4. The inspection type belongs to an eligible cycle inspection category.
5. The subsequent inspection score is available.
6. The subsequent score is finite and nonnegative.

Eligible target inspection types are:

- Cycle Inspection / Initial Inspection.
- Cycle Inspection / Re-inspection.

The eligibility process produces 44,002 modeling observations.

The next observed inspection must satisfy these requirements. Ineligible subsequent outcomes are excluded rather than automatically replaced with a later eligible inspection.

Consequently, predictive results are conditional on subsequent observed inspections satisfying the defined target eligibility criteria.

## 8. Predictive Targets

### 8.1 Regression Target

The regression target is the numerical inspection score of the subsequent eligible inspection:

```text
target_score
```

Regression estimates are evaluated in inspection points.

Negative regression predictions are constrained to zero where applicable in the regression prediction utilities.

### 8.2 Classification Target

The binary classification target is:

```text
target_unfavorable = 1 if target_score >= 14
target_unfavorable = 0 otherwise
```

The analytical positive class represents unfavorable numerical inspection scores.

The binary target is not equivalent to an official regulatory grade determination.

Additional score severity categories are retained for descriptive evaluation.

| Severity category | Numerical score interval |
|---|---|
| A-range score | 0 to less than 14 |
| B-range score | 14 to less than 28 |
| C-range score | 28 or greater |

## 9. Chronological Evaluation

Random observation splitting is not used because historical prediction observations have a chronological structure.

The final evaluation uses fixed-cutoff forecasting, allowing previously observed historical information to be carried forward to an evaluation boundary.

The configured boundaries are:

- Validation start: January 15, 2025.
- Test start: June 12, 2025.

Partition membership is primarily based on the subsequent target inspection date.

Training targets occur before the validation boundary.

Validation targets occur between the validation and test boundaries.

Test targets occur on or after the test boundary.

### 9.1 Effective Prediction Date

For training observations:

```text
prediction_date = reference_date
```

For validation observations:

```text
prediction_date = max(reference_date, validation_start_date)
```

For test observations:

```text
prediction_date = max(reference_date, test_start_date)
```

A retained prediction must satisfy:

```text
reference_date <= prediction_date < target_inspection_date
```

Observations whose target events occur on the effective prediction date are excluded.

This approach permits an establishment's historical information to remain available after a model becomes available for evaluation, without treating predictions as having been made before the corresponding model could have been fitted.

### 9.2 Model Availability

Training and validation outcomes used for final development fitting must occur before the corresponding test prediction dates.

Partition integrity is checked through:

- Within-partition chronological validity.
- Between-partition model availability.
- Unique target inspection identifiers.
- Disjoint retained target memberships.
- Reconciliation of retained and excluded observations.

### 9.3 Final Population

| Partition | Observations |
|---|---:|
| Training | 30,784 |
| Validation | 6,464 |
| Test | 6,559 |
| Boundary exclusions | 195 |
| Total eligible observations | 44,002 |

The retained population contains 43,807 observations, representing 99.56% of the eligible dataset.

### 9.4 Information Staleness

The fixed-cutoff design permits historical information to be carried forward without refreshing it using subsequent outcomes.

Two evaluation variables measure prediction timing:

- Historical information age: prediction date minus reference date.
- Realized forecast horizon: target date minus prediction date.

Neither variable is included in the predictor allowlist.

In the reference test population:

- 5,762 observations use carried-forward information.
- Carried-forward predictions represent 87.85% of test observations.
- Median historical information age is 322 days.
- Median realized forecast horizon is 62 days.

These characteristics limit the interpretation of predictive performance and should be considered when comparing results across prediction timing groups.

## 10. Leakage Prevention

The project applies several safeguards against future-information leakage.

| Potential leakage source | Implemented safeguard |
|---|---|
| Subsequent inspection scores and outcomes | Restricted to targets and evaluation |
| Subsequent inspection type | Excluded from predictor allowlist |
| Full restaurant-history summaries | Used for descriptive analysis |
| Same-day event ordering | Aggregated at the inspection-day level |
| Repeated violation information | Restricted to observations through the reference date |
| Realized forecast horizon | Retained only for retrospective evaluation |
| Data preprocessing | Fitted using the applicable model-fitting population |
| Hyperparameter selection | Performed using validation observations |
| Classification threshold selection | Performed using validation observations |
| Final model reconsideration | Test results do not retrospectively change selection |

Automated tests additionally assess whether changes to future observations alter previously constructed historical predictors.

These safeguards address the implemented chronological data structure but cannot eliminate every potential limitation of retrospective administrative records.

In particular, inspection-date availability does not independently establish that every recorded attribute was available in its final published form on that date.

## 11. Model Preprocessing

Preprocessing is implemented through reusable scikit-learn transformation pipelines.

Numerical predictors receive median imputation and missingness indicators.

Categorical predictors receive explicit missing-category imputation and one-hot encoding, with unknown categories ignored during transformation.

Numerical standardization is applied where appropriate for the learned model configuration.

Candidate preprocessing pipelines are fitted using training observations.

Following validation-based model selection, final learned pipelines are refitted using the combined training and validation population.

No test outcomes are used to estimate preprocessing parameters.

## 12. Regression Model Development

The regression framework evaluates three reference baselines:

1. Median baseline.
2. Historical score baseline.
3. Historical inspection-type median baseline.

The historical inspection-type median baseline uses the latest historical inspection type, rather than the future target inspection type.

Context-specific medians are estimated from the applicable development population, with an overall development median used as a fallback for unavailable or unseen categories.

Learned regression methods include:

- Linear regression.
- Ridge regression.
- Random forest regression.
- Histogram gradient boosting regression.

Controlled hyperparameter experiments are performed using predefined candidate configurations and chronological validation performance.

The tuning process is not an exhaustive search.

### 12.1 Regression Evaluation Metrics

| Metric | Interpretation |
|---|---|
| MAE | Mean absolute prediction error in inspection points |
| RMSE | Root mean squared error, emphasizing larger errors |
| R² | Predictive performance relative to the observed target mean |

Validation MAE is the primary model-selection criterion, followed by RMSE.

Reference baselines remain eligible for overall selection.

### 12.2 Final Regression Evaluation

The historical inspection-type median baseline achieved the best validation MAE and was retained as the overall selected prediction method.

The strongest learned regression configuration was Ridge Regression — Tuned 2.

Applicable baseline statistics and the strongest learned configuration were re-estimated using the combined training and validation population before test evaluation.

| Method | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|
| Selected historical inspection-type median baseline | 9.632 | 15.918 | -0.182 |
| Strongest learned Ridge Regression | 9.222 | 13.972 | 0.089 |

Although Ridge Regression achieved better held-out test metrics, the overall prediction method was not changed retrospectively.

This preserves validation-based model selection and avoids selecting a model on the basis of its final test performance.

## 13. Classification Model Development

The classification framework evaluates four reference baselines:

1. Majority class baseline.
2. Historical score baseline.
3. Always-unfavorable baseline.
4. Historical inspection-type prevalence baseline.

Learned classification methods include:

- Logistic regression.
- Decision tree classification.
- Random forest classification.
- Histogram gradient boosting classification.

Reference classification baselines use a fixed decision threshold of 0.50.

Learned classification candidates undergo controlled hyperparameter and threshold experiments using validation observations.

### 13.1 Decision Threshold Selection

Candidate decision thresholds range from 0.10 to 0.90 in increments of 0.05.

Positive-class F1-score is the primary selection criterion, supported by average precision and balanced accuracy.

The always-unfavorable baseline is included explicitly because high positive-class recall alone does not demonstrate meaningful discrimination.

### 13.2 Final Classification Evaluation

Logistic Regression — Tuned 1 was selected with a decision threshold of 0.25.

The selected learned configuration was refitted using the combined training and validation population.

Its validation-selected decision threshold remained fixed during final test evaluation.

| Metric | Test result |
|---|---:|
| Accuracy | 0.574 |
| Balanced accuracy | 0.608 |
| Precision | 0.490 |
| Recall | 0.805 |
| F1-score | 0.609 |
| ROC-AUC | 0.686 |
| Average precision | 0.607 |
| Brier score | 0.222 |

The retained threshold favors detecting unfavorable inspection outcomes while producing additional false positives.

Refitting can change the probability distribution, meaning that the previously selected threshold may not remain optimal after refitting.

The test population is not used to recalibrate probabilities or optimize the retained threshold.

No separate independent probability calibration procedure is performed.

## 14. Model Interpretation

Interpretation focuses on the strongest learned models selected through validation.

The strongest learned regression model is interpreted independently of the overall selected regression baseline.

The interpretation workflow includes:

- Native model interpretation.
- Individual permutation importance.
- Grouped permutation importance.
- Cross-model feature importance comparisons.
- Descriptive Spearman rank comparisons.

Permutation importance evaluates changes in predictive performance after historical input information is disrupted.

Grouped permutation importance examines historical feature groups collectively.

Feature importance can be affected by predictor dependence, model structure, sample composition, and the evaluation metric.

Importance measures do not establish causality.

The interpretation analyses are retrospective and do not drive further test-based model selection.

## 15. Analytical and Engineering Validation

The project incorporates validation at multiple levels:

- Raw data and cleaning reconciliation.
- Inspection reconstruction consistency.
- Historical feature integrity.
- Predictive target eligibility.
- Chronological partition integrity.
- Reusable modeling utility behavior.
- Checkpoint dependency integrity.
- End-to-end notebook execution.
- Analytical output equivalence.

The reference implementation passed 70 automated tests and 231 analytical equivalence checks following isolated pipeline execution.

Detailed reproduction procedures are documented in the [Reproducibility Guide](reproducibility.md).

## 16. Methodological Limitations

The analysis is subject to several limitations.

### Source data limitations

- Inspection histories may be incomplete.
- Source records may be updated retrospectively.
- Inspection and reporting practices may vary over time.
- Restaurant characteristics may change between observed inspections.

### Modeling limitations

- Predictions are conditional on the subsequent observed inspection satisfying target eligibility requirements.
- The analysis does not predict whether or when an inspection will occur.
- Establishments may appear across chronological partitions.
- Performance on entirely unseen establishments is not separately established.
- Historical information may become stale before the next inspection.
- Regression and classification results demonstrate limited predictive capability.
- Predicted probabilities are not independently calibrated.

### Evaluation limitations

The same historical dataset informed the original implementation and subsequent methodological refinement.

Although the final modeling workflow preserves chronological model selection and test evaluation, the revised retrospective test assessment is not an independent external validation.

The findings should not be interpreted as evidence of operational readiness or causal food safety risk factors.

## 17. Supporting Resources

- [Project overview](../README.md)
- [Data dictionary](data_dictionary.md)
- [Reproducibility guide](reproducibility.md)
- [Modeling configuration](../results/05_feature_engineering/modeling_preparation/modeling_configuration.json)
- [Modeling column registry](../results/05_feature_engineering/target_definition/modeling_column_registry.csv)
- [Regression test performance](../results/06_regression/regression_test_performance.csv)
- [Classification test performance](../results/07_classification/classification_test_performance.csv)
- [Consolidated analytical findings](../results/09_project_summary/consolidated_analytical_findings.md)