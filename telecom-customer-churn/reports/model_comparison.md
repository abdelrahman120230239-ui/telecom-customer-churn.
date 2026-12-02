# Model comparison and retention policy

**Gradient Boosting** led five-fold cross-validation with 0.674 average precision. On 1,409 held-out sample profiles, the calibrated pipeline reached 0.844 ROC-AUC and 0.653 average precision. The frozen 39% contact cutoff flagged 407 profiles (28.9%) and captured 236 of 374 observed sample churners.

## Data and split

The source is IBM’s Telco Customer Churn **sample dataset**. The binary target is `Churn`, encoded as 1 for `Yes`. One row describes one customer profile. The sample has neither dated snapshots nor a follow-up horizon, and the analysis assumes the retained billing and service fields are available at score time. A randomly held-out result estimates performance within this sample.

| Partition | Profiles | Churners |
| --- | --- | --- |
| fit | 4,225 | 1,121 |
| calibration | 704 | 187 |
| policy | 705 | 187 |
| test | 1,409 | 374 |

Feature exploration used the fit partition. Its churn prevalence was 26.5%, and it contained 0 missing values among retained predictors. The full CSV had 11 blank `TotalCharges` values after parsing. In the fit partition, all 6 missing totals belonged to zero-tenure profiles. Cumulative charges were excluded because tenure and monthly charges already capture related information and the measurement cutoff is undocumented. Customer IDs were excluded. Gender, senior-citizen status, household partner and dependents were left out of scoring. Gender and senior-citizen status were used for descriptive subgroup evaluation.

Contract showed a strong gradient in the fit data. Observed churn was 42.6% for month-to-month, 11.6% for one-year, and 3.2% for two-year contracts. The [category table](eda_category_rates.csv) also covers internet service, payment method and technical support.

![Exploratory analysis on the fit partition](figures/eda.png)

## Cross-validation

The pipeline derives an indicator for tenure under 12 months and counts active internet add-ons. Numeric imputation and scaling and categorical imputation and one-hot encoding are fitted within each fold. Model search uses stratified five-fold CV on the fit partition. Candidate ranking uses mean average precision to emphasize ranking of churners in an imbalanced sample. The three learned candidates have close CV scores, and fold SD describes variation across folds.

| Model | Mean AP | AP fold SD | Mean ROC-AUC | Mean Brier |
| --- | --- | --- | --- | --- |
| Gradient Boosting | 0.674 | 0.012 | 0.846 | 0.134 |
| Logistic Regression | 0.671 | 0.015 | 0.847 | 0.134 |
| Random Forest | 0.671 | 0.013 | 0.846 | 0.160 |
| Dummy Classifier | 0.265 | 0.000 | 0.500 | 0.195 |

The selected parameters were `learning_rate=0.03`, `max_depth=3`, `n_estimators=200`. The [search results](hyperparameter_search.csv) include every candidate and each fold’s metrics. The [CV comparison](cv_model_comparison.csv) includes the winning parameters per family.

## Frozen holdout evaluation

All four raw candidates use a common 0.50 classification cutoff. The calibrated winner uses the preselected contact cutoff. AP is step-weighted average precision and the primary precision–recall metric. Trapezoidal PR-AUC uses linear interpolation. For the constant dummy score, interpolation to the PR endpoint inflates this area. Its AP of 0.265 equals holdout prevalence.

| Model | Cutoff | Precision | Recall | F1 | ROC-AUC | AP | PR-AUC (trap.) | Brier | Log loss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dummy Classifier | 0.50 | 0.000 | 0.000 | 0.000 | 0.500 | 0.265 | 0.633 | 0.195 | 0.579 |
| Logistic Regression | 0.50 | 0.649 | 0.524 | 0.580 | 0.840 | 0.632 | 0.631 | 0.139 | 0.423 |
| Random Forest | 0.50 | 0.534 | 0.765 | 0.629 | 0.843 | 0.638 | 0.637 | 0.162 | 0.485 |
| Gradient Boosting | 0.50 | 0.675 | 0.521 | 0.588 | 0.844 | 0.653 | 0.652 | 0.136 | 0.418 |
| Calibrated winner | 0.39 | 0.580 | 0.631 | 0.604 | 0.844 | 0.653 | 0.652 | 0.136 | 0.419 |

The winner’s sigmoid calibration was fitted on the separate calibration partition, keeping the base pipeline frozen. Its held-out Brier score moved from 0.1360 to 0.1364, and log loss moved from 0.4179 to 0.4190 (lower is better). The reliability plot and [bin counts](calibration_bins.csv) show where model scores align with observed churn. The monotonic sigmoid preserves the model’s risk ordering.

At the contact cutoff the confusion matrix has 864 true negatives, 171 false positives, 138 false negatives and 236 true positives.

![ROC, precision–recall and reliability curves](figures/holdout_curves.png)

![Confusion matrix for the selected policy](figures/confusion_matrix.png)

## Threshold and retention economics

Assume a $10 cost per contact, a 20% incremental success rate among contacted people who would churn, and $200 contribution margin per incremental save. Assume the same cost, success rate and margin across profiles and no gain from contacting a non-churner. The illustrative net value equals $40 × true positives − $10 × contacts. These are scenario inputs. The sample supplies neither treatment outcomes nor financial measurements.

With these assumptions the unconstrained break-even score is 25%. A maximum 30% contact rate was imposed on the policy-validation split. The grid tested cutoffs from 0.05 to 0.99 in 0.01 increments plus a no-contact rule. Among feasible rules, it maximized net value, breaking ties by fewer contacts and then a higher cutoff. The selected cutoff was 39% with 210 validation contacts (29.8%) and $2,900 in illustrative validation value. The no-contact rule uses 1.01 as a sentinel above all probabilities.

| Rule | Cutoff | Contacts | Rate | True positives | Illustrative net USD |
| --- | --- | --- | --- | --- | --- |
| Selected | 0.39 | 407 | 28.9% | 236 | 5,370 |
| Default | 0.50 | 300 | 21.3% | 198 | 4,920 |
| Break-even | 0.25 | 573 | 40.7% | 301 | 6,310 |
| No contacts | 1.01 | 0 | 0.0% | 0 | 0 |

The 25% break-even rule exceeded capacity in the holdout. The selected rule met capacity in this sample. A fixed probability cutoff can exceed capacity when the score distribution shifts. Where capacity is strict, cap the eligible queue at the number of available contact slots. The [validation sweep](threshold_policy_validation.csv) and [holdout scenario table](test_policy_comparison.csv) retain the full threshold-selection and comparison results.

![Illustrative value and contact rate on policy validation](figures/threshold_validation.png)

## Segment performance

The same cutoff applies to every slice. Month-to-month profiles had a 52.3% contact rate versus 0.0% for two-year profiles. Read this with each segment’s prevalence, recall and false-positive rate. Slices overlap, and a missing precision means the model contacted nobody in that slice. Small counts and wide sampling uncertainty limit demographic comparisons. [Segment CSV](test_segments.csv)

| Segment | Level | Profiles | Churners | Churn rate | Mean risk | Contact rate | Precision | Recall | False-positive rate | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Contract | Month-to-month | 773 | 329 | 42.6% | 42.7% | 52.3% | 58.4% | 71.7% | 37.8% | 0.199 |
| Contract | One year | 300 | 36 | 12.0% | 10.0% | 1.0% | 0.0% | 0.0% | 1.1% | 0.097 |
| Contract | Two year | 336 | 9 | 2.7% | 3.6% | 0.0% | — | 0.0% | 0.0% | 0.026 |
| tenure_band | 0–11 | 431 | 209 | 48.5% | 47.9% | 60.3% | 63.5% | 78.9% | 42.8% | 0.198 |
| tenure_band | 12–35 | 377 | 102 | 27.1% | 26.6% | 30.5% | 50.4% | 56.9% | 20.7% | 0.155 |
| tenure_band | 36+ | 601 | 63 | 10.5% | 10.9% | 5.3% | 40.6% | 20.6% | 3.5% | 0.080 |
| InternetService | DSL | 484 | 97 | 20.0% | 18.7% | 17.1% | 53.0% | 45.4% | 10.1% | 0.121 |
| InternetService | Fiber optic | 613 | 252 | 41.1% | 42.6% | 51.9% | 59.4% | 75.0% | 35.7% | 0.187 |
| InternetService | No | 312 | 25 | 8.0% | 6.7% | 1.9% | 50.0% | 12.0% | 1.0% | 0.062 |
| SeniorCitizen | No | 1,187 | 276 | 23.3% | 23.9% | 25.3% | 55.7% | 60.5% | 14.6% | 0.126 |
| SeniorCitizen | Yes | 222 | 98 | 44.1% | 39.8% | 48.2% | 64.5% | 70.4% | 30.6% | 0.190 |
| gender | Female | 687 | 193 | 28.1% | 26.4% | 29.5% | 59.6% | 62.7% | 16.6% | 0.142 |
| gender | Male | 722 | 181 | 25.1% | 26.4% | 28.3% | 56.4% | 63.5% | 16.5% | 0.131 |

## Explainability

Exact SHAP attributes the calibrated probability to six feature groups. It enumerates all group coalitions and averages unobserved groups over 24 fit-partition reference profiles. Grouping keeps linked phone fields and linked internet add-ons together. Cross-group mixtures can still create uncommon billing and service combinations. Values depend on the reference sample and describe associations learned by the model.

The largest mean absolute contributions across 64 randomly sampled test profiles came from Contract, Internet and add-ons, Tenure. The two local figures show the highest- and lowest-scoring test examples (93.7% and 0.9% against a 34.9% reference baseline). These examples illustrate how groups move individual scores. The signed contributions add to each prediction when added to the baseline. [SHAP importance CSV](shap_importance.csv) · [Local example CSV](shap_examples.csv)

![Grouped SHAP feature importance](figures/shap_importance.png)

![Grouped SHAP contributions for the high-scoring example](figures/shap_above_threshold.png)

![Grouped SHAP contributions for the low-scoring example](figures/shap_below_threshold.png)

## Limits of the evidence

A single random holdout on the IBM sample cannot establish future performance or validate a date-based prediction horizon. The CSV does not document predictor availability at a production cutoff, so temporal leakage cannot be fully ruled out. Subgroup results are descriptive, including for demographics omitted from the predictors. Score calibration may shift with prevalence and product mix. SHAP and churn labels do not estimate the causal effect of an intervention. A production use case would require dated observations and outcome windows, validation on later periods and a controlled retention experiment.
