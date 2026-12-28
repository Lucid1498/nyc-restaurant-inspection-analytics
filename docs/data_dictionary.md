# Data Dictionary

## 1. Overview

This document describes the original NYC restaurant inspection dataset, reconstructed analytical datasets, historical predictors, predictive targets, temporal metadata, and intermediate checkpoint files used in the NYC Restaurant Inspection Analytics project.

Variable definitions reflect the transformations implemented in the project source modules.

All source column names are normalized into lowercase snake_case during ingestion.

## 2. Dataset Source

| Attribute | Description |
|---|---|
| Dataset | DOHMH New York City Restaurant Inspection Results |
| Provider | NYC Department of Health and Mental Hygiene |
| Platform | NYC Open Data |
| Dataset identifier | 43nn-pn8j |
| Reference snapshot | October 22, 2025 |
| Original records | 290,666 |
| Original variables | 27 |
| Original granularity | Violation-level inspection records |

Source: [NYC Open Data](https://data.cityofnewyork.us/Health/DOHMH-New-York-City-Restaurant-Inspection-Results/43nn-pn8j)

## 3. Data Type Conventions

The following semantic data types are used throughout this document.

| Type | Description |
|---|---|
| Identifier | String representing an establishment, inspection, or geographic identifier |
| String | Textual or categorical value |
| Integer | Discrete numerical value |
| Float | Continuous numerical value or proportion |
| Boolean | True or false indicator |
| Date | Calendar date represented through a datetime-compatible data type |
| Category | Discrete analytical category |

Physical pandas and Arrow data types may differ from these semantic definitions.

Identifiers such as CAMIS, ZIP codes, building identifiers, and geographic codes are preserved as strings where appropriate to prevent unintended numerical transformations or loss of leading zeros.

Missing values are not automatically interpreted as zero.

## 4. Raw Dataset Variables

The original dataset contains 27 variables before data cleaning or feature construction.

| Variable | Semantic type | Description |
|---|---|---|
| `camis` | Identifier | Unique establishment identification number assigned by DOHMH |
| `dba` | String | Establishment's recorded doing-business-as name |
| `boro` | Category | New York City borough associated with the establishment |
| `building` | Identifier | Building number associated with the establishment address |
| `street` | String | Street name associated with the establishment |
| `zipcode` | Identifier | Postal ZIP code |
| `phone` | String | Recorded establishment telephone number |
| `cuisine_description` | Category | Recorded cuisine or food establishment category |
| `inspection_date` | Date | Date on which the inspection occurred |
| `action` | Category | Recorded inspection action or outcome description |
| `violation_code` | Identifier | Code identifying a documented violation |
| `violation_description` | String | Description of the documented violation |
| `critical_flag` | Category | Recorded criticality classification of the violation |
| `score` | Float | Numerical inspection score |
| `grade` | Category | Recorded inspection letter grade or administrative grading category |
| `grade_date` | Date | Date associated with the recorded inspection grade |
| `record_date` | Date | Date associated with the published dataset record |
| `inspection_type` | Category | Inspection purpose, cycle, or inspection program |
| `latitude` | Float | Geographic latitude in decimal degrees |
| `longitude` | Float | Geographic longitude in decimal degrees |
| `community_board` | Identifier | NYC community board geographic identifier |
| `council_district` | Identifier | NYC City Council district identifier |
| `census_tract` | Identifier | Census tract identifier |
| `bin` | Identifier | Building Identification Number |
| `bbl` | Identifier | Borough, Block, and Lot property identifier |
| `nta` | Identifier | Neighborhood Tabulation Area code |
| `location` | String | Source geographic location representation |

### 4.1 Raw Data Missingness

Selected variables with substantial missingness in the reference dataset are listed below.

| Variable | Missing records | Missing percentage |
|---|---:|---:|
| `grade_date` | 156,458 | 53.83% |
| `grade` | 148,784 | 51.19% |
| `score` | 16,271 | 5.60% |
| `violation_description` | 6,170 | 2.12% |
| `violation_code` | 6,170 | 2.12% |
| `inspection_type` | 3,880 | 1.33% |
| `cuisine_description` | 3,880 | 1.33% |
| `camis` | 0 | 0.00% |

Missing scores and grades may reflect inspection purposes, administrative processes, or unavailable recorded outcomes.

A missing violation code is not equivalent to definitive evidence that an establishment had no food safety violations.

Complete report: [Column profile](../results/01_data_profiling/column_profile.csv).

## 5. Data Cleaning and Validation

### 5.1 Cleaning Rules

| Condition | Treatment |
|---|---|
| Exact duplicate records | Removed |
| Invalid CAMIS identifiers | Excluded from inspection reconstruction |
| Missing inspection date | Excluded |
| Placeholder inspection date of 1900-01-01 | Excluded |
| Missing inspection type | Excluded |
| Inspection date later than record date | Excluded |
| Negative or non-finite inspection score | Replaced with missing value |
| Invalid borough label | Replaced with missing value |
| Invalid or incomplete coordinate pair | Both coordinates replaced with missing values |
| Geographic coordinates outside configured NYC bounds | Flagged |
| Blank textual values | Standardized as missing values |
| Text inconsistencies | Whitespace removed and selected categories standardized |

The reference cleaning process removed six exact duplicates and structurally excluded 3,880 records, producing 286,780 cleaned records.

### 5.2 Derived Violation-Level Variables

The cleaned violation-level dataset contains the original variables and the following five derived indicators.

| Variable | Type | Definition |
|---|---|---|
| `outside_nyc_bounds` | Boolean | Valid coordinate pair outside configured NYC geographic bounds |
| `has_violation` | Boolean | A non-missing violation code is documented |
| `is_critical_violation` | Boolean | Documented violation classified as Critical |
| `is_noncritical_violation` | Boolean | Documented violation classified as Not Critical |
| `unknown_violation_criticality` | Boolean | Documented violation without a recognized critical or noncritical classification |

The three violation criticality indicators are mutually exclusive for documented violation records.

The excluded inspection-record dataset additionally contains `exclusion_reason`, which identifies the first applicable structural exclusion criterion.

## 6. Analytical Granularity and Keys

The project distinguishes between violation records, inspection events, restaurant inspection days, restaurant histories, and predictive observations.

| Analytical level | Key or identifying attributes |
|---|---|
| Cleaned violation record | Source record attributes |
| Reconstructed inspection event | `camis`, `inspection_date`, `inspection_type` |
| Restaurant inspection day | `camis`, `inspection_date` |
| Restaurant summary | `camis` |
| Historical predictor observation | `camis`, `reference_date` |
| Eligible prediction observation | `target_inspection_id`, with associated historical reference information |

The reconstructed inspection event key is a project-defined candidate key, rather than an official source inspection identifier.

### 6.1 Reconstructed Inspection Identifier

The `inspection_id` variable is generated using SHA-256 over:

```text
camis|YYYY-MM-DD|inspection_type
```

This provides a stable project-specific identifier for reconstructed inspection events.

It does not replace the source establishment identifier.

## 7. Reconstructed Inspection Events

The inspection-event dataset contains 91,822 reconstructed events and 40 columns.

### 7.1 Identification and Inspection Attributes

| Variable | Definition |
|---|---|
| `camis` | Establishment identifier |
| `inspection_date` | Reconstructed inspection date |
| `inspection_type` | Inspection purpose or type |
| `inspection_id` | Stable reconstructed event identifier |
| `raw_record_count` | Number of cleaned source records associated with the event |
| `boro` | Consistent recorded borough within the inspection group |
| `cuisine_description` | Consistent recorded cuisine within the inspection group |
| `score` | Consistent recorded inspection score |
| `grade` | Consistent recorded inspection grade |
| `grade_date` | Consistent recorded grade date |
| `action` | Consistent recorded inspection action |
| `record_date` | Latest record date within the inspection group |

### 7.2 Violation Aggregation Variables

| Variable | Definition |
|---|---|
| `violation_record_count` | Number of documented violation records |
| `unique_violation_codes` | Number of distinct documented violation codes |
| `critical_violation_count` | Number of documented critical violation records |
| `noncritical_violation_count` | Number of documented noncritical violation records |
| `unknown_criticality_count` | Number of documented violations with unknown criticality |
| `has_documented_violation` | Indicator that at least one violation is documented |
| `has_critical_violation` | Indicator that at least one critical violation is documented |
| `has_unknown_criticality` | Indicator that at least one documented violation has unknown criticality |
| `critical_violation_share` | Critical violation records divided by documented violation records |

The critical violation share is missing when no documented violation records are available.

### 7.3 Inspection Attribute Conflict Variables

| Variable | Definition |
|---|---|
| `distinct_scores` | Number of distinct non-missing scores within the inspection group |
| `distinct_grades` | Number of distinct non-missing grades |
| `distinct_boroughs` | Number of distinct non-missing borough values |
| `distinct_cuisines` | Number of distinct non-missing cuisine values |
| `distinct_grade_dates` | Number of distinct non-missing grade dates |
| `distinct_actions` | Number of distinct non-missing actions |
| `score_conflict` | More than one distinct recorded score |
| `grade_conflict` | More than one distinct recorded grade |
| `outcome_conflict` | Score conflict or grade conflict |

Conflicting inspection attributes are replaced with missing values instead of selecting an arbitrary conflicting observation.

### 7.4 Outcome Availability Variables

| Variable | Definition |
|---|---|
| `has_score` | Reconstructed inspection has an available numerical score |
| `has_recorded_grade` | Reconstructed inspection has a recorded grade |
| `has_standard_grade` | Recorded grade belongs to A, B, or C |

### 7.5 Temporal and Same-Day Variables

| Variable | Definition |
|---|---|
| `inspection_year` | Calendar year of the inspection |
| `inspection_month` | Calendar month |
| `inspection_quarter` | Calendar quarter |
| `inspection_weekday` | Calendar weekday name |
| `inspection_year_month` | Monthly calendar period |
| `same_day_inspection_count` | Number of reconstructed events for the same restaurant and date |
| `multiple_same_day_inspections` | Indicator that more than one inspection event occurred on the same date |

## 8. Restaurant-Level Datasets

### 8.1 Restaurant Inventory

The restaurant inventory preserves valid establishment identifiers and associated recorded characteristics before structural inspection-record exclusions.

| Variable | Definition |
|---|---|
| `camis` | Establishment identifier |
| `boro` | Recorded borough |
| `cuisine_description` | Recorded cuisine category |

The inventory contains 30,520 unique establishment identifiers.

The construction deduplicates establishment-characteristic combinations; CAMIS alone is therefore not assumed to be a universal uniqueness constraint for the inventory schema.

### 8.2 Restaurant Summary

The restaurant summary contains one row per establishment with eligible reconstructed inspection observations.

| Variable | Definition |
|---|---|
| `camis` | Establishment identifier |
| `inspection_count` | Total reconstructed inspection events |
| `distinct_inspection_dates` | Number of distinct observed inspection dates |
| `first_inspection_date` | Earliest observed inspection date |
| `latest_inspection_date` | Latest observed inspection date |
| `scored_inspection_count` | Number of events with usable numerical scores |
| `graded_inspection_count` | Number of events with standard A, B, or C grades |
| `mean_inspection_score` | Mean available inspection score |
| `median_inspection_score` | Median available inspection score |
| `total_violation_records` | Cumulative documented violation records |
| `total_critical_violation_records` | Cumulative documented critical violation records |
| `inspections_with_critical_violations` | Number of events containing documented critical violations |
| `observed_history_days` | Days between earliest and latest observed inspections |
| `mean_violations_per_inspection` | Documented violation records per reconstructed event |
| `critical_inspection_share` | Proportion of events with documented critical violations |

The reference restaurant summary contains 26,640 establishments and 15 columns.

These are retrospective full-history summaries. They must not be used directly as historical predictors for earlier inspection outcomes.

## 9. Restaurant Inspection-Day Dataset

Inspection events are aggregated by establishment and calendar date to prevent arbitrary ordering of events occurring on the same day.

| Variable | Definition |
|---|---|
| `camis` | Establishment identifier |
| `inspection_date` | Observed inspection date |
| `daily_inspection_count` | Number of reconstructed inspection events on the date |
| `daily_scored_inspection_count` | Number of events with usable scores |
| `daily_mean_score` | Mean available event score for the date |
| `daily_min_score` | Minimum available event score |
| `daily_max_score` | Maximum available event score |
| `daily_violation_count` | Total documented violation records |
| `daily_critical_violation_count` | Total documented critical violations |
| `daily_noncritical_violation_count` | Total documented noncritical violations |
| `daily_unknown_criticality_count` | Total documented violations with unknown criticality |
| `daily_inspections_with_critical` | Number of events containing documented critical violations |
| `daily_inspections_with_violations` | Number of events containing documented violations |
| `daily_boro` | Consistent recorded borough for the date |
| `daily_cuisine` | Consistent recorded cuisine for the date |
| `distinct_boroughs` | Number of distinct non-missing borough values |
| `distinct_cuisines` | Number of distinct non-missing cuisine values |
| `daily_inspection_type` | Inspection type or explicit mixed-type category |
| `distinct_inspection_types` | Number of distinct inspection types |
| `single_event_score` | Recorded score for an unambiguous single-event date |
| `single_event_grade` | Recorded grade for an unambiguous single-event date |
| `single_event_id` | Reconstructed inspection identifier for a single-event date |
| `multiple_daily_events` | Indicator that multiple inspection events occurred on the date |

Conflicting daily borough and cuisine attributes are replaced with missing values.

Same-day events with multiple inspection types are represented by the category `Multiple inspection types`.

Single-event target attributes are invalidated for multiple-event dates.

## 10. Historical Feature Dictionary

Historical predictors are calculated separately for each establishment using information observed through its reference date.

The finalized modeling framework contains:

- 52 active predictors.
- 49 numerical predictors.
- 3 categorical predictors.
- 6 historical feature groups.

Recent score and violation windows use up to three relevant historical inspection days.

All proportions are expressed on a zero-to-one scale unless explicitly reported as percentages.

### 10.1 Historical Inspection Activity — 9 Predictors

| Predictor | Type | Definition |
|---|---|---|
| `historical_inspection_dates` | Integer | Cumulative number of distinct observed inspection dates |
| `historical_inspection_count` | Integer | Cumulative number of reconstructed inspection events |
| `historical_coverage_days` | Integer | Days between first observed inspection and reference date |
| `days_since_previous_inspection` | Float | Days between the latest two observed inspection dates |
| `historical_mean_inspection_gap_days` | Float | Mean interval between observed historical inspection dates |
| `historical_events_per_inspection_day` | Float | Mean inspection events per observed historical date |
| `reference_month` | Integer | Reference date month, from 1 to 12 |
| `reference_quarter` | Integer | Reference date quarter, from 1 to 4 |
| `reference_weekday` | Integer | Reference weekday, with Monday = 0 and Sunday = 6 |

### 10.2 Historical Scores — 15 Predictors

| Predictor | Type | Definition |
|---|---|---|
| `historical_scored_inspection_count` | Integer | Cumulative historical events with usable numerical scores |
| `historical_scored_days` | Integer | Cumulative historical dates with usable scores |
| `historical_score_availability` | Float | Proportion of historical events with usable scores |
| `historical_latest_score` | Float | Mean score from the most recent scored inspection date |
| `days_since_latest_score` | Float | Days between the reference date and most recent scored date |
| `historical_mean_score` | Float | Mean of historical inspection-day mean scores |
| `historical_median_score` | Float | Median of historical inspection-day mean scores |
| `historical_min_score` | Float | Minimum historical inspection-day mean score |
| `historical_max_score` | Float | Maximum historical inspection-day mean score |
| `historical_score_std` | Float | Sample standard deviation of historical inspection-day mean scores |
| `historical_score_range` | Float | Maximum minus minimum historical inspection-day mean score |
| `recent_mean_score` | Float | Mean score over up to three most recent scored inspection days |
| `recent_score_std` | Float | Sample standard deviation across recent scored inspection days |
| `historical_previous_score` | Float | Mean score on the second most recent scored inspection date |
| `historical_latest_score_change` | Float | Latest available day mean score minus the previous available day mean score |

Numerical inspection score features are expressed in inspection points.

Unavailable historical scores and undefined standard deviations remain missing until model preprocessing.

### 10.3 Historical Violations — 18 Predictors

| Predictor | Type | Definition |
|---|---|---|
| `historical_total_violations` | Integer | Cumulative documented violation records |
| `historical_total_critical_violations` | Integer | Cumulative documented critical violations |
| `historical_total_noncritical_violations` | Integer | Cumulative documented noncritical violations |
| `historical_total_unknown_criticality` | Integer | Cumulative documented violations with unknown criticality |
| `historical_inspections_with_critical` | Integer | Cumulative events with documented critical violations |
| `historical_inspections_with_violations` | Integer | Cumulative events with documented violations |
| `historical_mean_violations` | Float | Cumulative documented violations per historical event |
| `historical_mean_critical_violations` | Float | Cumulative documented critical violations per historical event |
| `historical_critical_inspection_rate` | Float | Proportion of historical events with documented critical violations |
| `historical_documented_violation_rate` | Float | Proportion of historical events with documented violations |
| `historical_critical_violation_share` | Float | Critical violations divided by total documented historical violations |
| `latest_day_mean_violations` | Float | Documented violations per event on the reference date |
| `latest_day_mean_critical_violations` | Float | Documented critical violations per event on the reference date |
| `latest_day_has_critical_violation` | Integer | Binary indicator of documented critical violations on the reference date |
| `recent_mean_violations` | Float | Documented violations per event across up to three recent inspection days |
| `recent_mean_critical_violations` | Float | Documented critical violations per event across recent inspection days |
| `recent_critical_inspection_rate` | Float | Proportion of recent events containing documented critical violations |
| `recent_vs_historical_violation_change` | Float | Recent mean violations minus cumulative historical mean violations |

Historical violation measures count documented events and violation records.

Zero documented violations should not be interpreted as proof that no unobserved violation occurred.

### 10.4 Historical Violation Recurrence — 6 Predictors

| Predictor | Type | Definition |
|---|---|---|
| `historical_unique_violation_codes` | Integer | Number of distinct historically documented violation codes |
| `historical_recurring_violation_codes` | Integer | Number of historical codes documented on at least two distinct dates |
| `latest_day_unique_violation_codes` | Integer | Number of distinct violation codes documented on the reference date |
| `latest_day_repeated_violation_codes` | Integer | Number of reference-date codes documented on an earlier date |
| `historical_recurring_code_share` | Float | Proportion of distinct historical codes documented repeatedly |
| `latest_day_repeated_code_share` | Float | Proportion of reference-date codes documented previously |

Recurrence is evaluated across distinct inspection dates rather than repeated occurrences within one inspection date.

This prevents multiple same-day violation records from artificially creating historical recurrence.

### 10.5 Historical Categorical Characteristics — 3 Predictors

| Predictor | Type | Definition |
|---|---|---|
| `historical_boro` | Category | Most recent available historical borough assignment |
| `historical_cuisine` | Category | Most recent available historical cuisine category |
| `historical_latest_inspection_type` | Category | Reference-date inspection type or explicit mixed-type indicator |

### 10.6 Historical Inspection Context — 1 Predictor

| Predictor | Type | Definition |
|---|---|---|
| `latest_day_inspection_count` | Integer | Number of reconstructed inspection events on the historical reference date |

### 10.7 Feature Group Reconciliation

| Feature group | Predictors |
|---|---:|
| Historical inspection activity | 9 |
| Historical scores | 15 |
| Historical violations | 18 |
| Historical violation recurrence | 6 |
| Historical categorical characteristics | 3 |
| Historical inspection context | 1 |
| **Total** | **52** |

The explicit predictor allowlist is maintained in [feature_engineering.py](../src/feature_engineering.py).

The finalized modeling column registry is available in [modeling_column_registry.csv](../results/05_feature_engineering/target_definition/modeling_column_registry.csv).

## 11. Prediction Candidates and Target Variables

Prediction candidates associate an observed restaurant inspection history with its next observed inspection date.

The initial candidate population contains 56,352 observations.

After chronological, structural, inspection-type, and score eligibility filtering, 44,002 observations remain.

### 11.1 Identification and Historical Reference Variables

| Variable | Type | Role | Definition |
|---|---|---|---|
| `camis` | Identifier | Identification | Establishment identification number |
| `reference_date` | Date | Historical reference | Most recent observed historical inspection date associated with the candidate |

Neither variable is directly included as a model predictor.

Calendar characteristics derived from the reference date are included through the approved historical feature list.

### 11.2 Future Inspection Attributes

| Variable | Type | Definition |
|---|---|---|
| `target_inspection_date` | Date | Date of the next observed inspection |
| `target_daily_inspection_count` | Integer | Number of events occurring on the target date |
| `target_inspection_type` | Category | Inspection type associated with the subsequent target date |
| `target_inspection_id` | Identifier | Reconstructed identifier for the subsequent single-event inspection |
| `target_score` | Float | Numerical score of the subsequent eligible inspection |
| `target_recorded_grade` | Category | Recorded grade of the subsequent eligible inspection |
| `target_days_until_inspection` | Float | Realized days between reference date and subsequent inspection date |

These variables contain subsequent inspection information and must not be used as historical predictors.

The `target_score` variable is used as the dependent variable for regression.

### 11.3 Constructed Target and Audit Variables

| Variable | Type | Definition |
|---|---|---|
| `target_unfavorable` | Integer | Binary classification target: 1 for score >= 14, otherwise 0 |
| `target_risk_label` | Category | Human-readable favorable or unfavorable score label |
| `target_score_severity` | Category | Score-based A-range, B-range, or C-range severity category |
| `target_year` | Integer | Calendar year of the target inspection |

The binary classification target is derived from the numerical inspection score, not directly from the officially recorded restaurant grade.

### 11.4 Predictive Target Thresholds

| Score interval | Severity category | Classification value |
|---|---|---:|
| 0 to less than 14 | A-range score | 0 |
| 14 to less than 28 | B-range score | 1 |
| 28 or greater | C-range score | 1 |

These score-based severity categories support analytical classification and subgroup evaluation.

They should not be interpreted as replacements for recorded administrative grades.

### 11.5 Target Eligibility

Eligible prediction observations must satisfy the following conditions:

1. Target inspection date occurs after the historical reference date.
2. The subsequent inspection date contains exactly one reconstructed event.
3. The target inspection identifier is available.
4. The target inspection type is eligible.
5. The target numerical score is available.
6. The target score is finite and nonnegative.

Eligible inspection types:

- Cycle Inspection / Initial Inspection.
- Cycle Inspection / Re-inspection.

Rejected candidates are preserved in the excluded prediction candidate dataset with the variable `target_exclusion_reason`.

Sequential exclusion counts reconcile to the original prediction candidate population.

## 12. Temporal Partitioning and Prediction Metadata

The final modeling design uses fixed chronological cutoffs.

| Partition | Target date condition | Retained observations |
|---|---|---:|
| Training | Before January 15, 2025 | 30,784 |
| Validation | On or after January 15, 2025 and before June 12, 2025 | 6,464 |
| Test | On or after June 12, 2025 | 6,559 |
| Boundary exclusions | Prediction date does not strictly precede the target date | 195 |

The partition counts reconcile to all 44,002 eligible observations.

### 12.1 Prediction Timing Variables

| Variable | Type | Definition |
|---|---|---|
| `prediction_date` | Date | Effective date at which the prediction is considered to be made |
| `history_age_days` | Integer | Days between historical reference date and effective prediction date |
| `forecast_horizon_days` | Integer | Realized days between prediction date and target date |
| `is_carried_forward` | Boolean | Indicator that historical information predates the effective prediction date |
| `boundary_exclusion_reason` | String | Explanation for excluding an observation at an evaluation boundary |

Training prediction dates equal historical reference dates.

Validation and test prediction dates are the later of the historical reference date and the applicable model-availability cutoff.

The following chronology must hold for retained observations:

```text
reference_date <= prediction_date < target_inspection_date
```

Historical information is not refreshed using future inspection outcomes.

All prediction timing metadata is excluded from the model predictor set.

### 12.2 Information Age and Forecast Horizon

The variable `history_age_days` measures the age of the available historical information at prediction time.

The variable `forecast_horizon_days` measures the realized interval until the future target outcome.

The realized forecast horizon is not known in advance and is therefore restricted to retrospective evaluation.

## 13. Modeling Preprocessing

The predictor allowlist distinguishes historical input variables from identifiers, targets, and future outcome metadata.

| Predictor type | Preprocessing treatment |
|---|---|
| Numerical | Median imputation with missing-value indicators |
| Categorical | Missing-category imputation |
| Categorical encoding | One-hot encoding with unknown categories ignored |
| Numerical scaling | Standardization where applicable to the selected model pipeline |

The categorical missing-value label is:

```text
__MISSING__
```

Preprocessing parameters are fitted using the applicable model-fitting data.

Evaluation partitions must not determine imputation values, encoding categories, model-selection thresholds, or fitted model parameters.

The reference modeling configuration retains all 52 candidate historical predictors.

Configuration: [modeling_configuration.json](../results/05_feature_engineering/modeling_preparation/modeling_configuration.json).

## 14. Processed Dataset Checkpoints

Processed datasets are stored in Parquet format under `data/processed/`.

Their analytical purposes are documented below.

| Checkpoint file | Analytical purpose |
|---|---|
| `cleaned_violation_records.parquet` | Cleaned source records and derived violation indicators |
| `excluded_inspection_records.parquet` | Structurally excluded source records and exclusion reasons |
| `restaurant_inventory.parquet` | Valid establishment identifiers and recorded characteristics |
| `inspection_events.parquet` | Reconstructed individual inspection events |
| `restaurant_summary.parquet` | Retrospective restaurant-level descriptive statistics |
| `restaurant_inspection_days.parquet` | Establishment-date aggregated inspection events |
| `historical_inspection_features.parquet` | Chronological historical features and supporting attributes |
| `inspection_prediction_candidates.parquet` | Historical observations matched to their next inspection dates |
| `eligible_inspection_modeling_dataset.parquet` | Eligible observations and constructed predictive targets |
| `excluded_prediction_candidates.parquet` | Rejected prediction candidates and exclusion reasons |
| `training_modeling_dataset.parquet` | Training observations with prediction metadata |
| `validation_modeling_dataset.parquet` | Validation observations with prediction metadata |
| `test_modeling_dataset.parquet` | Held-out chronological test observations |
| `temporal_boundary_excluded_dataset.parquet` | Excluded evaluation-boundary observations |
| `regression_test_predictions.parquet` | Regression test predictions and associated evaluation attributes |
| `classification_test_predictions.parquet` | Classification test probabilities, predictions, and evaluation attributes |

The reference checkpoint population consists of 16 processed DataFrame files.

These datasets are generated locally and excluded from Git version control.

## 15. Checkpoint Metadata Schema

Every checkpoint has an associated JSON metadata manifest.

For a DataFrame checkpoint:

```text
inspection_events.parquet
inspection_events.parquet.metadata.json
```

The manifest records artifact integrity, schema details, and upstream dependencies.

| Metadata field | Definition |
|---|---|
| `schema_version` | Version of the checkpoint metadata format |
| `artifact_type` | Artifact classification, such as dataframe or model |
| `artifact_path` | Project-relative path to the associated artifact |
| `created_at_utc` | UTC artifact metadata creation timestamp |
| `sha256` | SHA-256 fingerprint of the artifact contents |
| `size_bytes` | Artifact size in bytes |
| `dependencies` | Collection of upstream dependency paths and content hashes |
| `details` | Artifact-specific descriptive and schema metadata |

For DataFrame checkpoints, artifact-specific details include the observation count and ordered column names.

Dependency entries contain:

- `path`: project-relative dependency location.
- `sha256`: exact content fingerprint of the dependency.

The dependency system detects missing or outdated upstream artifacts and source code changes.

The precise physical schema of each generated DataFrame can be inspected from its metadata manifest or Parquet schema.

## 16. Fitted Model Artifacts

The fitted learned model pipelines are stored locally under `artifacts/models/`.

| Artifact | Description |
|---|---|
| `best_learned_regression_pipeline.joblib` | Strongest regression model selected among learned candidates through validation |
| `best_learned_classification_pipeline.joblib` | Strongest learned classification pipeline selected through validation |

Both artifacts include fitted preprocessing and model components.

Each fitted pipeline has an associated `.metadata.json` integrity manifest.

The learned regression pipeline may differ from the overall validation-selected prediction method when a statistical baseline achieves better validation performance.

Joblib files should only be loaded from trusted sources.

## 17. Interpretation and Usage Notes

- Inspection scores represent recorded inspection outcomes rather than continuous measurements of food safety conditions.
- Recorded grades and score-derived severity categories are distinct variables.
- Documented violation counts do not capture unobserved violations.
- Restaurant-level retrospective summaries must not be substituted for chronological historical predictors.
- Historical predictors are not causal indicators.
- Future inspection attributes and realized prediction horizons must remain excluded from model inputs.
- DataFrame and model checkpoints should be regenerated when validated upstream dependencies change.
- The project is intended for retrospective analytical evaluation rather than operational public health decision-making.

## 18. Related Documentation and Source Modules

| Resource | Location |
|---|---|
| Project overview | [README](../README.md) |
| Data acquisition | [data_acquisition.py](../src/data_acquisition.py) |
| Data validation | [data_validation.py](../src/data_validation.py) |
| Data preparation | [data_preparation.py](../src/data_preparation.py) |
| Historical feature engineering | [feature_engineering.py](../src/feature_engineering.py) |
| Modeling preparation | [modeling_preparation.py](../src/modeling_preparation.py) |
| Project configuration | [config.py](../src/config.py) |
| Checkpoint management | [checkpoints.py](../src/checkpoints.py) |
| Modeling variable registry | [modeling_column_registry.csv](../results/05_feature_engineering/target_definition/modeling_column_registry.csv) |
| Consolidated findings | [consolidated_analytical_findings.md](../results/09_project_summary/consolidated_analytical_findings.md) |