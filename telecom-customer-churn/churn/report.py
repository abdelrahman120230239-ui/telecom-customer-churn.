"""Generate the human-readable model comparison report from run outputs."""
import json

import pandas as pd

from churn.data import REPORTS
from churn.policy import BREAK_EVEN, CONTACT_CAP, CONTACT_COST, INCREMENTAL_SAVE_RATE, RETAINED_MARGIN


def markdown_table(data, formats):
    header = "| " + " | ".join(label for _, label, _ in formats) + " |"
    separator = "| " + " | ".join("---" for _ in formats) + " |"
    rows = []
    for _, row in data.iterrows():
        values = [
            "—" if pd.isna(row[key]) else format(row[key], spec) for key, _, spec in formats
        ]
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join([header, separator, *rows])


def run():
    meta = json.loads((REPORTS / "run_metadata.json").read_text())
    eda = json.loads((REPORTS / "eda_summary.json").read_text())
    cv, test, policy, segments, profile, importance, local, sweep = [
        pd.read_csv(REPORTS / name) for name in (
            "cv_model_comparison.csv", "test_model_comparison.csv", "test_policy_comparison.csv",
            "test_segments.csv", "eda_category_rates.csv", "shap_importance.csv",
            "shap_examples.csv", "threshold_policy_validation.csv",
        )
    ]
    best = cv.iloc[0]
    raw = test.loc[test["model"].eq(meta["winner"])].iloc[0]
    calibrated = test.loc[test["model"].eq("Calibrated winner")].iloc[0]
    test_set = meta["partitions"]["test"]
    test_prevalence = test_set["churners"] / test_set["rows"]
    selected = policy.loc[policy["policy"].eq("Selected")].iloc[0]
    validation = sweep.loc[sweep["selected"]].iloc[0]
    rates = profile.loc[profile["feature"].eq("Contract")].set_index("level")["rate"]
    contract = segments.loc[segments["segment"].eq("Contract")].set_index("level")
    features = ", ".join(importance.iloc[:3, 0])
    high = local.iloc[0]
    low = local.iloc[1]
    counts = markdown_table(
        pd.DataFrame.from_dict(meta["partitions"], orient="index").rename_axis("name").reset_index(),
        [("name", "Partition", ""), ("rows", "Profiles", ",d"), ("churners", "Churners", ",d")],
    )
    cv_table = markdown_table(cv, [
        ("model", "Model", ""), ("cv_average_precision", "Mean AP", ".3f"),
        ("cv_ap_std", "AP fold SD", ".3f"), ("cv_roc_auc", "Mean ROC-AUC", ".3f"),
        ("cv_brier", "Mean Brier", ".3f"),
    ])
    test_table = markdown_table(test, [
        ("model", "Model", ""), ("threshold", "Cutoff", ".2f"),
        ("precision", "Precision", ".3f"), ("recall", "Recall", ".3f"), ("f1", "F1", ".3f"),
        ("roc_auc", "ROC-AUC", ".3f"), ("average_precision", "AP", ".3f"),
        ("pr_auc_trapezoidal", "PR-AUC (trap.)", ".3f"),
        ("brier", "Brier", ".3f"), ("log_loss", "Log loss", ".3f"),
    ])
    policy_table = markdown_table(policy, [
        ("policy", "Rule", ""), ("threshold", "Cutoff", ".2f"),
        ("contacts", "Contacts", ",d"), ("contact_rate", "Rate", ".1%"),
        ("true_positives", "True positives", ",d"), ("value_usd", "Illustrative net USD", ",.0f"),
    ])
    segment_table = markdown_table(segments, [
        ("segment", "Segment", ""), ("level", "Level", ""), ("rows", "Profiles", ",d"),
        ("churners", "Churners", ",d"), ("prevalence", "Churn rate", ".1%"),
        ("mean_score", "Mean risk", ".1%"), ("contact_rate", "Contact rate", ".1%"),
        ("precision", "Precision", ".1%"), ("recall", "Recall", ".1%"),
        ("false_positive_rate", "False-positive rate", ".1%"), ("brier", "Brier", ".3f"),
    ])
    params = ", ".join(
        f"`{name.removeprefix('model__')}={value}`"
        for name, value in json.loads(best["best_params"]).items()
    )
    report = f"""# Model comparison and retention policy

**{meta['winner']}** led five-fold cross-validation with {best['cv_average_precision']:.3f} average precision. On {test_set['rows']:,} held-out sample profiles, the calibrated pipeline reached {calibrated['roc_auc']:.3f} ROC-AUC and {calibrated['average_precision']:.3f} average precision. The frozen {calibrated['threshold']:.0%} contact cutoff flagged {selected['contacts']:,} profiles ({selected['contact_rate']:.1%}) and captured {int(calibrated['tp']):,} of {test_set['churners']:,} observed sample churners.

## Data and split

The source is IBM’s Telco Customer Churn **sample dataset**. The binary target is `Churn`, encoded as 1 for `Yes`. One row describes one customer profile. The sample has neither dated snapshots nor a follow-up horizon, and the analysis assumes the retained billing and service fields are available at score time. A randomly held-out result estimates performance within this sample.

{counts}

Feature exploration used the fit partition. Its churn prevalence was {eda['prevalence']:.1%}, and it contained {eda['missing_predictor_cells']} missing values among retained predictors. The full CSV had {eda['sample_missing_by_column']['TotalCharges']} blank `TotalCharges` values after parsing. In the fit partition, all {eda['missing_by_column']['TotalCharges']} missing totals belonged to zero-tenure profiles. Cumulative charges were excluded because tenure and monthly charges already capture related information and the measurement cutoff is undocumented. Customer IDs were excluded. Gender, senior-citizen status, household partner and dependents were left out of scoring. Gender and senior-citizen status were used for descriptive subgroup evaluation.

Contract showed a strong gradient in the fit data. Observed churn was {rates['Month-to-month']:.1%} for month-to-month, {rates['One year']:.1%} for one-year, and {rates['Two year']:.1%} for two-year contracts. The [category table](eda_category_rates.csv) also covers internet service, payment method and technical support.

![Exploratory analysis on the fit partition](figures/eda.png)

## Cross-validation

The pipeline derives an indicator for tenure under 12 months and counts active internet add-ons. Numeric imputation and scaling and categorical imputation and one-hot encoding are fitted within each fold. Model search uses stratified five-fold CV on the fit partition. Candidate ranking uses mean average precision to emphasize ranking of churners in an imbalanced sample. The three learned candidates have close CV scores, and fold SD describes variation across folds.

{cv_table}

The selected parameters were {params}. The [search results](hyperparameter_search.csv) include every candidate and each fold’s metrics. The [CV comparison](cv_model_comparison.csv) includes the winning parameters per family.

## Frozen holdout evaluation

All four raw candidates use a common 0.50 classification cutoff. The calibrated winner uses the preselected contact cutoff. AP is step-weighted average precision and the primary precision–recall metric. Trapezoidal PR-AUC uses linear interpolation. For the constant dummy score, interpolation to the PR endpoint inflates this area. Its AP of {test_prevalence:.3f} equals holdout prevalence.

{test_table}

The winner’s sigmoid calibration was fitted on the separate calibration partition, keeping the base pipeline frozen. Its held-out Brier score moved from {raw['brier']:.4f} to {calibrated['brier']:.4f}, and log loss moved from {raw['log_loss']:.4f} to {calibrated['log_loss']:.4f} (lower is better). The reliability plot and [bin counts](calibration_bins.csv) show where model scores align with observed churn. The monotonic sigmoid preserves the model’s risk ordering.

At the contact cutoff the confusion matrix has {int(calibrated['tn']):,} true negatives, {int(calibrated['fp']):,} false positives, {int(calibrated['fn']):,} false negatives and {int(calibrated['tp']):,} true positives.

![ROC, precision–recall and reliability curves](figures/holdout_curves.png)

![Confusion matrix for the selected policy](figures/confusion_matrix.png)

## Threshold and retention economics

Assume a ${CONTACT_COST} cost per contact, a {INCREMENTAL_SAVE_RATE:.0%} incremental success rate among contacted people who would churn, and ${RETAINED_MARGIN} contribution margin per incremental save. Assume the same cost, success rate and margin across profiles and no gain from contacting a non-churner. The illustrative net value equals ${RETAINED_MARGIN * INCREMENTAL_SAVE_RATE:.0f} × true positives − ${CONTACT_COST} × contacts. These are scenario inputs. The sample supplies neither treatment outcomes nor financial measurements.

With these assumptions the unconstrained break-even score is {BREAK_EVEN:.0%}. A maximum {CONTACT_CAP:.0%} contact rate was imposed on the policy-validation split. The grid tested cutoffs from 0.05 to 0.99 in 0.01 increments plus a no-contact rule. Among feasible rules, it maximized net value, breaking ties by fewer contacts and then a higher cutoff. The selected cutoff was {validation['threshold']:.0%} with {int(validation['contacts']):,} validation contacts ({validation['contact_rate']:.1%}) and ${validation['value_usd']:,.0f} in illustrative validation value. The no-contact rule uses 1.01 as a sentinel above all probabilities.

{policy_table}

The {BREAK_EVEN:.0%} break-even rule exceeded capacity in the holdout. The selected rule met capacity in this sample. A fixed probability cutoff can exceed capacity when the score distribution shifts. Where capacity is strict, cap the eligible queue at the number of available contact slots. The [validation sweep](threshold_policy_validation.csv) and [holdout scenario table](test_policy_comparison.csv) retain the full threshold-selection and comparison results.

![Illustrative value and contact rate on policy validation](figures/threshold_validation.png)

## Segment performance

The same cutoff applies to every slice. Month-to-month profiles had a {contract.loc['Month-to-month', 'contact_rate']:.1%} contact rate versus {contract.loc['Two year', 'contact_rate']:.1%} for two-year profiles. Read this with each segment’s prevalence, recall and false-positive rate. Slices overlap, and a missing precision means the model contacted nobody in that slice. Small counts and wide sampling uncertainty limit demographic comparisons. [Segment CSV](test_segments.csv)

{segment_table}

## Explainability

Exact SHAP attributes the calibrated probability to six feature groups. It enumerates all group coalitions and averages unobserved groups over 24 fit-partition reference profiles. Grouping keeps linked phone fields and linked internet add-ons together. Cross-group mixtures can still create uncommon billing and service combinations. Values depend on the reference sample and describe associations learned by the model.

The largest mean absolute contributions across 64 randomly sampled test profiles came from {features}. The two local figures show the highest- and lowest-scoring test examples ({high['prediction']:.1%} and {low['prediction']:.1%} against a {high['baseline']:.1%} reference baseline). These examples illustrate how groups move individual scores. The signed contributions add to each prediction when added to the baseline. [SHAP importance CSV](shap_importance.csv) · [Local example CSV](shap_examples.csv)

![Grouped SHAP feature importance](figures/shap_importance.png)

![Grouped SHAP contributions for the high-scoring example](figures/shap_above_threshold.png)

![Grouped SHAP contributions for the low-scoring example](figures/shap_below_threshold.png)

## Limits of the evidence

A single random holdout on the IBM sample cannot establish future performance or validate a date-based prediction horizon. The CSV does not document predictor availability at a production cutoff, so temporal leakage cannot be fully ruled out. Subgroup results are descriptive, including for demographics omitted from the predictors. Score calibration may shift with prevalence and product mix. SHAP and churn labels do not estimate the causal effect of an intervention. A production use case would require dated observations and outcome windows, validation on later periods and a controlled retention experiment.
"""
    (REPORTS / "model_comparison.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    run()
