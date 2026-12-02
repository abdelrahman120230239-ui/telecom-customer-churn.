# Project plan

| Stage | Outcome | Reproduction |
| --- | --- | --- |
| 1. Problem framing and source | Define the customer snapshot, binary target and retention decision. Pin the IBM CSV and verify its hash. | `python -m churn.data` |
| 2. Exploration and data quality | Profile the fit partition, check missingness and imbalance, audit the available predictors and visualize service and billing patterns. | `python -m churn.eda` |
| 3. Model development | Tune four complete pipelines with five-fold stratified cross-validation, select by average precision, calibrate on separate data and lock a threshold on policy validation. | `python -m churn.train` |
| 4. Held-out evaluation | Evaluate the frozen choices on the held-out test set. Export ranking, classification, calibration, threshold, subgroup and SHAP results. | `python -m churn.evaluate` |
| 5. Delivery and verification | Generate the report, run unit and integration tests, and launch the demo from the saved pipeline. | `python -m churn.report`, `python -m pytest -q`, `python -m streamlit run app.py` |

## Business question

Given a customer's service and billing profile at a decision point, what is their estimated likelihood of churn, and should they enter a contact queue subject to a budget?

The observation unit is a customer profile. The target is IBM's binary `Churn` field, with `Yes` encoded as 1. The CSV provides no observation dates or event history. The analysis assumes retained predictors are available when the score is requested. Their chronology relative to the label cannot be verified, so this is a snapshot classification exercise. It cannot validate a future prediction horizon such as 30 days.

The project uses the IBM Telco Customer Churn **sample** dataset for demonstration. The examples, measured performance and illustrative business assumptions do not establish results for real telecom customers.

## Evaluation decisions

- Use stratified random splits because the supplied file contains one row per customer ID and no dates for a temporal split. Use separate fit, calibration, policy validation and test sets.
- Rank candidate pipelines by mean cross-validated average precision. Report uncertainty across folds as standard deviation, with no significance claim. Compare threshold-specific holdout metrics at 0.50 for the four raw candidates.
- Fit a sigmoid on the winner's frozen scores, then lock the contact threshold using only policy validation. Check whether calibration helped on the holdout.
- Use grouped SHAP on calibrated probabilities. Assess retention-policy behavior across contract, tenure, internet service and demographic audit segments. Audit slices are descriptive and may be small.
