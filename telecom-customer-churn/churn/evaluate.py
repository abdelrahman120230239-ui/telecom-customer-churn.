"""Generate the frozen test evaluation, segment analysis and explanations."""
import json
from hashlib import sha256

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, log_loss, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve,
)

from churn.data import ARTIFACTS, FIGURES, REPORTS, SEED, SHA256, load_data, make_splits
from churn.explain import explain_prediction, plot_contributions
from churn.plots import NAVY, PALETTE, STYLE, TEAL, save
from churn.policy import BREAK_EVEN, CONTACT_CAP, NO_CONTACT, policy_outcome
from churn.schema import FEATURES


def score_metrics(y, scores, threshold):
    predicted = scores >= threshold
    precision, recall, _ = precision_recall_curve(y, scores)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": threshold,
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y, scores),
        "average_precision": average_precision_score(y, scores),
        "pr_auc_trapezoidal": auc(recall, precision),
        "brier": brier_score_loss(y, scores),
        "log_loss": log_loss(y, scores),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def segment_metrics(test, scores, threshold):
    analysis = test.assign(
        score=scores,
        tenure_band=pd.cut(
            test["tenure"], [-1, 11, 35, np.inf], labels=["0–11", "12–35", "36+"],
        ),
        SeniorCitizen=test["SeniorCitizen"].map({0: "No", 1: "Yes"}),
    )
    results = []
    for field in ("Contract", "tenure_band", "InternetService", "SeniorCitizen", "gender"):
        for level, group in analysis.groupby(field, observed=True):
            actual, predicted = group["Churn"], group["score"] >= threshold
            tn, fp, fn, tp = confusion_matrix(actual, predicted, labels=[0, 1]).ravel()
            results.append({
                "segment": field, "level": level, "rows": len(group),
                "churners": int(actual.sum()), "prevalence": actual.mean(),
                "mean_score": group["score"].mean(), "contact_rate": predicted.mean(),
                "precision": tp / (tp + fp) if tp + fp else np.nan,
                "recall": tp / (tp + fn) if tp + fn else np.nan,
                "false_positive_rate": fp / (fp + tn) if fp + tn else np.nan,
                "brier": brier_score_loss(actual, group["score"]),
            })
    return pd.DataFrame(results)


def performance_plots(y, scores_by_model, threshold):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    calibration_rows = []
    for (name, scores), color in zip(scores_by_model.items(), PALETTE, strict=True):
        fpr, tpr, _ = roc_curve(y, scores)
        precision, recall, _ = precision_recall_curve(y, scores)
        observed, predicted = calibration_curve(y, scores, n_bins=10, strategy="uniform")
        axes[0].plot(fpr, tpr, label=name, color=color, linewidth=1.8)
        axes[1].plot(recall, precision, label=name, color=color, linewidth=1.8)
        axes[2].plot(predicted, observed, "o-", color=color, linewidth=1.6, markersize=4)
        bin_ids = np.searchsorted(np.linspace(0, 1, 11)[1:-1], scores, side="left")
        counts = np.bincount(bin_ids, minlength=10)
        for count, mean_score, observed_rate in zip(counts[counts > 0], predicted, observed):
            calibration_rows.append({
                "model": name, "rows": int(count), "mean_score": mean_score,
                "observed_rate": observed_rate,
            })
    axes[0].plot([0, 1], [0, 1], "--", color="#8794a2", linewidth=1)
    axes[1].axhline(y.mean(), linestyle="--", color="#8794a2", linewidth=1)
    axes[2].plot([0, 1], [0, 1], "--", color="#8794a2", linewidth=1)
    for ax, title, x, label in zip(
        axes, ["ROC", "Precision–recall", "Reliability"],
        ["False positive rate", "Recall", "Mean predicted probability"],
        ["True positive rate", "Precision", "Observed churn rate"], strict=True,
    ):
        ax.set(title=title, xlabel=x, ylabel=label, xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
        ax.grid(alpha=0.55)
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.suptitle("Held-out performance", fontsize=16, fontweight="bold")
    save(fig, FIGURES / "holdout_curves.png")
    pd.DataFrame(calibration_rows).to_csv(REPORTS / "calibration_bins.csv", index=False)

    predicted = scores_by_model["Calibrated winner"] >= threshold
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.8, 4), layout="constrained")
    image = ax.imshow(matrix, cmap="Blues", vmin=0)
    for (i, j), count in np.ndenumerate(matrix):
        ax.text(j, i, str(count), ha="center", va="center", fontsize=15,
                color="white" if count > matrix.max() / 2 else NAVY)
    ax.set(
        title=f"Calibrated winner · threshold {threshold:.2f}", ylabel="Observed", xlabel="Predicted",
        xticks=[0, 1], yticks=[0, 1], xticklabels=["Stayed", "Churned"],
        yticklabels=["Stayed", "Churned"],
    )
    fig.colorbar(image, ax=ax, shrink=0.85, label="Customers")
    save(fig, FIGURES / "confusion_matrix.png")


def policy_plot():
    sweep = pd.read_csv(REPORTS / "threshold_policy_validation.csv")
    sweep = sweep.loc[sweep["threshold"].lt(1)]
    selected = sweep.loc[sweep["selected"]]
    fig, (value, capacity) = plt.subplots(
        2, 1, figsize=(8.2, 6), sharex=True, layout="constrained",
    )
    value.plot(sweep["threshold"], sweep["value_usd"], color=TEAL, linewidth=2)
    value.scatter(selected["threshold"], selected["value_usd"], color=NAVY, zorder=3)
    value.set(title="Threshold selection · policy validation", ylabel="Illustrative value (USD)")
    value.axhline(0, color="#8695a4", linewidth=0.8)
    capacity.plot(sweep["threshold"], sweep["contact_rate"] * 100, color=TEAL, linewidth=2)
    capacity.scatter(selected["threshold"], selected["contact_rate"] * 100, color=NAVY, zorder=3)
    capacity.axhline(CONTACT_CAP * 100, linestyle="--", color="#8794a2", label="Capacity limit")
    capacity.set(xlabel="Churn probability threshold", ylabel="Contact rate (%)")
    for ax in (value, capacity):
        for threshold in selected["threshold"]:
            ax.axvline(threshold, linestyle=":", color=NAVY, label="Selected cutoff")
        ax.grid(alpha=0.45)
    capacity.legend(frameon=False)
    save(fig, FIGURES / "threshold_validation.png")


def explain_holdout(model, background, test, scores, threshold):
    sample = test.loc[:, list(FEATURES)].sample(n=64, random_state=SEED)
    explanations = [
        explain_prediction(model, background, sample.loc[[index]]) for index in sample.index
    ]
    contributions = pd.DataFrame([item.contributions for item in explanations])
    importance = contributions.abs().mean().sort_values(ascending=False)
    importance.rename("mean_abs_shap").to_csv(REPORTS / "shap_importance.csv")
    fig, ax = plt.subplots(figsize=(7, 3.7), layout="constrained")
    values = importance.sort_values() * 100
    bars = ax.barh(values.index, values, color=TEAL)
    ax.bar_label(bars, fmt="%.1f", padding=3)
    ax.set(xlim=(0, values.max() * 1.2), xlabel="Mean absolute contribution (percentage points)",
           title="Grouped SHAP importance · 64 held-out profiles")
    save(fig, FIGURES / "shap_importance.png")

    score_by_row = pd.Series(scores, index=test.index)
    cases = {
        "above_threshold": score_by_row.idxmax(),
        "below_threshold": score_by_row.idxmin(),
    }
    local_rows = []
    for label, index in cases.items():
        explanation = explain_prediction(model, background, test.loc[[index], list(FEATURES)])
        actual_label = "above_threshold" if explanation.probability >= threshold else "below_threshold"
        local_rows.append({
            "example": label, "policy_status": actual_label,
            "prediction": explanation.probability, "baseline": explanation.baseline,
            "observed_churn": int(test.at[index, "Churn"]), **explanation.contributions.to_dict(),
        })
        save(plot_contributions(explanation), FIGURES / f"shap_{label}.png")
    return pd.DataFrame(local_rows)


def run():
    FIGURES.mkdir(parents=True, exist_ok=True)
    bundle_path = ARTIFACTS / "churn_pipeline.joblib"
    bundle = joblib.load(bundle_path)
    metadata = bundle["metadata"]
    if metadata["source_sha256"] != SHA256 or metadata["seed"] != SEED:
        raise ValueError("Train the model on the current source and split configuration.")
    models = joblib.load(ARTIFACTS / "comparison_pipelines.joblib")
    test = make_splits(load_data()).test
    X, y = test.loc[:, list(FEATURES)], test["Churn"]
    model, threshold = bundle["model"], metadata["threshold"]
    scores_by_model = {name: fitted.predict_proba(X)[:, 1] for name, fitted in models.items()}
    scores = model.predict_proba(X)[:, 1]
    scores_by_model["Calibrated winner"] = scores
    comparison = pd.DataFrame([
        {"model": name, **score_metrics(y, values, threshold if name == "Calibrated winner" else 0.50)}
        for name, values in scores_by_model.items()
    ])
    comparison.to_csv(REPORTS / "test_model_comparison.csv", index=False)
    segments = segment_metrics(test, scores, threshold)
    segments.to_csv(REPORTS / "test_segments.csv", index=False)
    policies = pd.DataFrame([
        {"policy": name, **policy_outcome(y, scores, value)}
        for name, value in [
            ("Selected", threshold), ("Default", 0.50),
            ("Break-even", BREAK_EVEN), ("No contacts", NO_CONTACT),
        ]
    ])
    policies["within_capacity"] = policies["contact_rate"] <= CONTACT_CAP
    policies.to_csv(REPORTS / "test_policy_comparison.csv", index=False)
    with plt.rc_context(STYLE):
        performance_plots(y, scores_by_model, threshold)
        policy_plot()
        local = explain_holdout(model, bundle["background"], test, scores, threshold)
    local.to_csv(REPORTS / "shap_examples.csv", index=False)
    (REPORTS / "evaluation_manifest.json").write_text(json.dumps({
        "pipeline_sha256": sha256(bundle_path.read_bytes()).hexdigest(),
        "winner": metadata["winner"], "threshold": threshold, "test_rows": len(test),
        "test_churners": int(y.sum()), "sample_explanations": 64,
    }, indent=2) + "\n")
    print(comparison.to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
