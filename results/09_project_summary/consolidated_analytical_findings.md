### Consolidated Analytical Findings

#### Dataset and Inspection Coverage

- The original dataset contained **290,666 records**.
- The reconstructed dataset contained **91,822 inspection events**.
- The inspection history represented **26,640 restaurants**.
- The mean observed inspection score was **17.54 points**.
- The median observed inspection score was **12.00 points**.
- Approximately **77.77%** of reconstructed inspection events contained documented critical violations.

#### Historical Feature Engineering

- Historical reconstruction generated **56,352 prediction candidates**.
- Target eligibility requirements retained **44,002 modeling observations**.
- The initial historical feature registry contained **52 candidate predictors**.
- Training-derived feature screening retained **52 active predictors**.
- Chronological boundary exclusions removed **11,789 observations**.

#### Regression Performance

The validation-selected regression prediction method was **Histogram Gradient Boosting - Tuned 1**.

Its chronological test performance was:

- MAE: **9.240 inspection points**.
- RMSE: **14.511 inspection points**.
- R²: **0.130**.

The selected regression method **outperformed** the historical score persistence baseline on test MAE.

#### Classification Performance

The validation-selected classification prediction method was **Random Forest**.

The retained decision threshold was **0.25**.

Its chronological test performance was:

- Accuracy: **0.570**.
- Balanced accuracy: **0.614**.
- Precision: **0.489**.
- Recall: **0.870**.
- F1-score: **0.626**.
- ROC-AUC: **0.734**.
- Average precision: **0.672**.

The selected classification method **outperformed** the historical score baseline on test F1-score.

#### Model Interpretation

The strongest validation-selected learned regression model was **Histogram Gradient Boosting - Tuned 1**.

The strongest validation-selected learned classification model was **Random Forest**.

The leading individual regression predictor was **historical_cuisine**.

The leading individual classification predictor was **historical_previous_score**.

The leading regression feature group was **Historical violations**.

The leading classification feature group was **Historical violations**.

The descriptive Spearman correlation between model importance rankings was **0.389**.

A total of **6 predictors** exhibited positive importance and appeared among the ten leading predictors of both learned models.

These findings describe retrospective predictive performance and model behavior rather than causal relationships.
