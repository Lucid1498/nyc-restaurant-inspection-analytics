### Consolidated Analytical Findings

#### Dataset and Inspection Coverage

- Original dataset records: **290,666**.
- Reconstructed inspection events: **91,822**.
- Restaurants with inspection histories: **26,640**.
- Mean observed inspection score: **17.54 points**.
- Median observed inspection score: **12.00 points**.
- Inspection events with documented critical violations: **77.77%**.

#### Historical Feature Engineering

- Historical prediction candidates: **56,352**.
- Eligible modeling observations: **44,002**.
- Original historical predictors: **52**.
- Active modeling predictors: **52**.

#### Corrected Chronological Evaluation

The final evaluation uses fixed-cutoff forecasting with historical information carried forward where necessary.

- Training observations: **30,784**.
- Validation observations: **6,464**.
- Test observations: **6,559**.
- Boundary-day exclusions: **195**.
- Total retained observations: **43,807**.
- Eligible population retention: **99.56%**.

The original implementation retained a substantially narrower evaluation population because it excluded observations crossing reference-date boundaries.

The corrected methodology permits new predictions at evaluation boundaries using previously observed historical information.

#### Prediction Timing and Information Staleness

- Test predictions using carried-forward information: **5,762**.
- Carried-forward share: **87.85%**.
- Median historical information age: **322.0 days**.
- Median realized forecast horizon: **62.0 days**.

Prediction timing metadata is excluded from the model predictors.

#### Regression Performance

The validation-selected prediction method was **Historical Inspection-Type Median Baseline**.

Its chronological test performance was:

- MAE: **9.632 inspection points**.
- RMSE: **15.918 inspection points**.
- R²: **-0.182**.

Reference baseline comparisons:

- The selected regression method **outperformed** **Median Baseline** (baseline MAE: 9.716; relative MAE improvement: 0.86%).
- The selected regression method **outperformed** **Historical Score Baseline** (baseline MAE: 12.577; relative MAE improvement: 23.41%).
- The selected regression method **matched** **Historical Inspection-Type Median Baseline** (baseline MAE: 9.632; relative MAE improvement: 0.00%).

The strongest learned regression model was **Ridge Regression - Tuned 2**, with a test MAE of **9.222**.

#### Regression Performance by Prediction Timing

- **Carried-forward history**: 5,762 observations; MAE = 9.585; RMSE = 15.758.
- **Reference-date prediction**: 797 observations; MAE = 9.969; RMSE = 17.027.

#### Classification Performance

The validation-selected prediction method was **Logistic Regression - Tuned 1**.

Its retained decision threshold was **0.25**.

The chronological test positive-class prevalence was **41.27%**.

Selected-method test performance:

- Accuracy: **0.574**.
- Balanced accuracy: **0.608**.
- Precision: **0.490**.
- Recall: **0.805**.
- F1-score: **0.609**.
- ROC-AUC: **0.686**.
- Average precision: **0.607**.
- Brier score: **0.222**.

Reference baseline comparisons:

- The selected classification method **outperformed** **Majority Class Baseline** (baseline F1: 0.000; absolute F1 improvement: 0.609).
- The selected classification method **outperformed** **Historical Score Baseline** (baseline F1: 0.489; absolute F1 improvement: 0.120).
- The selected classification method **outperformed** **Always-Unfavorable Baseline** (baseline F1: 0.584; absolute F1 improvement: 0.025).
- The selected classification method **outperformed** **Historical Inspection-Type Prevalence Baseline** (baseline F1: 0.099; absolute F1 improvement: 0.510).

The strongest learned classifier was **Logistic Regression - Tuned 1**, with a test F1-score of **0.609** and ROC-AUC of **0.686**.

The selected classification method produced:

- True negatives: **1,584**.
- False positives: **2,268**.
- False negatives: **529**.
- True positives: **2,178**.

#### Classification Performance by Prediction Timing

- **Carried-forward history**: 5,762 observations; F1 = 0.606; balanced accuracy = 0.604; recall = 0.803.
- **Reference-date prediction**: 797 observations; F1 = 0.629; balanced accuracy = 0.633; recall = 0.815.

Differences between prediction timing groups are descriptive and may reflect population composition, inspection characteristics, class prevalence, and information staleness.

#### Model Interpretation

Interpretation is performed on the strongest validation-selected learned models, which may differ from the overall selected prediction methods.

- Leading regression predictor: **historical_inspection_dates**.
- Leading classification predictor: **historical_inspection_dates**.
- Leading regression feature group: **Historical violations**.
- Leading classification feature group: **Historical categorical characteristics**.
- Descriptive Spearman importance rank correlation: **0.512**.
- Shared leading positive-importance predictors: **7**.

#### Analytical Interpretation

Predictive value must be assessed relative to meaningful reference baselines rather than aggregate metrics alone.

The corrected results provide a retrospective assessment of subsequent eligible inspection outcomes using historical information.

The analysis does not establish causal relationships, independently calibrated probabilities, or operational readiness.

Because the same historical dataset informed the original implementation and methodological corrections, the revised test evaluation is not an independent external validation.
