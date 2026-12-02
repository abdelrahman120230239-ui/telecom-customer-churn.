# Telecom Customer Churn: Explainable Machine Learning

Estimate churn risk from a telecom service and billing snapshot, explain each score, and explore how a fixed contact budget changes the retention queue. This project uses IBM's Telco Customer Churn **sample dataset**. The results describe this sample and provide a portfolio demonstration. [IBM source CSV](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/1fd6fd70906479be1712e64cfc0ea89f58466629/data/Telco-Customer-Churn.csv)

## Run the demo

Use Python 3.12. The release includes the trained pipeline and 24 reference feature profiles for SHAP, so the demo can run before fetching the CSV or retraining.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m streamlit run app.py
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. The lock file records the versions used in the Linux run. `requirements.txt` pins the project's direct dependencies.

Open the local URL printed by Streamlit. Enter an account profile and select **Score customer**. The app returns a calibrated score, the 39% demo cutoff, and signed SHAP contributions in percentage points. Input checks cover missing fields, invalid numeric values, unknown categories and inconsistent service choices. Treat bundled Joblib artifacts as trusted executable data and load only trusted files.

## Measured results

Gradient Boosting had the highest mean average precision in five-fold development CV, 0.674. The other learned models were close. The calibrated Gradient Boosting pipeline achieved the following on 1,409 held-out profiles.

| Metric | Holdout result |
| --- | ---: |
| ROC-AUC | 0.844 |
| Average precision | 0.653 |
| Trapezoidal PR-AUC | 0.652 |
| Brier score | 0.1364 |
| Precision at the 39% cutoff | 0.580 |
| Recall at the 39% cutoff | 0.631 |
| F1 at the 39% cutoff | 0.604 |

The cutoff flagged 407 profiles (28.9%) and captured 236 of 374 observed churners. It was selected on policy validation under an illustrative 30% contact cap, $10 contact cost, 20% incremental save rate among would-be churners, and $200 retained margin. The resulting $5,370 net value is a scenario estimate based on test labels. Sigmoid calibration slightly increased holdout Brier score and log loss.

[Full model comparison and retention report](reports/model_comparison.md) · [Hyperparameter search](reports/hyperparameter_search.csv) · [Holdout metrics](reports/test_model_comparison.csv) · [Threshold sweep](reports/threshold_policy_validation.csv) · [Segment results](reports/test_segments.csv)

![Grouped SHAP importance on held-out sample profiles](reports/figures/shap_importance.png)

## Reproduce the run

Run all commands from the repository root. They fetch and verify the exact source CSV, explore only the fit partition, tune and save the pipelines, evaluate the frozen holdout, rebuild the report, and test the packaged prediction path.

```bash
python -m churn.data
python -m churn.eda
python -m churn.train --jobs 2
python -m churn.evaluate
python -m churn.report
python -m pytest -q
```

The downloader pins an IBM revision and SHA-256 digest. The CSV stays local and is excluded from Git. Seed 42 is the base seed for partitioning, CV, estimator randomness and SHAP sampling. The fit, sigmoid calibration, policy and test sets contain 4,225, 704, 705 and 1,409 rows, respectively. Customer IDs are unique. The four candidates are a prior-based Dummy Classifier, Logistic Regression, Random Forest and Gradient Boosting. Every trainable transform sits inside the cross-validated Scikit-learn pipeline. Model selection uses fit-only CV average precision. Calibration and threshold selection then run on their own partitions.

| Location | Contents |
| --- | --- |
| [PROJECT_PLAN.md](PROJECT_PLAN.md) | Business definition, target, modeling assumptions and plan |
| [churn/](churn/) | Pinned data source, schema, EDA, training, evaluation, policy, SHAP and report generation |
| [app.py](app.py) | Interactive single-profile scoring demo |
| [artifacts/](artifacts/) | Fitted preprocessing, estimators, calibrator, reference profiles and policy metadata |
| [reports/](reports/) | EDA, held-out evaluation, calibration, segment and threshold metrics, SHAP figures and run metadata |
| [tests/](tests/) | Schema, split, policy, metric, artifact, SHAP and Streamlit tests |

## Scope and limitations

The target `Churn=Yes` is IBM's sample label. Customer snapshots and churn outcomes have no dates or documented forecast horizon in this CSV. The analysis assumes the included predictors would be available at scoring time. Customer ID, cumulative charges and demographic fields are excluded from scoring. A production model would need a verified as-of feature cutoff, a defined prediction window, evaluation on later cohorts, and monitored performance and calibration.

The fixed cutoff illustrates how to prioritize a queue. Contact capacity depends on deployment volumes and score distributions. Churn risk and SHAP contributions describe model behavior and do not estimate who would respond to a retention intervention. A randomized treatment study would be needed to estimate incremental saves.
