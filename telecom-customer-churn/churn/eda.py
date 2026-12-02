"""Profile the fit partition before inspecting any held-out performance."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from churn.data import FIGURES, REPORTS, load_data, make_splits
from churn.plots import NAVY, ORANGE, STYLE, TEAL, save
from churn.schema import FEATURES


def run():
    data = load_data()
    fit = make_splits(data).fit
    FIGURES.mkdir(parents=True, exist_ok=True)
    missing = fit.isna().sum()
    overview = {
        "sample_rows": len(data),
        "sample_missing_by_column": {key: int(value) for key, value in data.isna().sum().items()},
        "partition": "fit", "rows": len(fit), "unique_customer_ids": fit["customerID"].nunique(),
        "churners": int(fit["Churn"].sum()), "prevalence": float(fit["Churn"].mean()),
        "missing_by_column": {key: int(value) for key, value in missing.items()},
        "tenure_zero_with_missing_total_charges": int(
            (fit["tenure"].eq(0) & fit["TotalCharges"].isna()).sum()
        ),
        "missing_predictor_cells": int(missing.loc[list(FEATURES)].sum()),
    }
    (REPORTS / "eda_summary.json").write_text(json.dumps(overview, indent=2) + "\n")
    fit[["tenure", "MonthlyCharges", "TotalCharges"]].describe().to_csv(
        REPORTS / "eda_numeric_summary.csv",
    )
    grouped = []
    for field in ("Contract", "InternetService", "PaymentMethod", "TechSupport"):
        summary = fit.groupby(field)["Churn"].agg(rows="size", churners="sum", rate="mean")
        grouped.append(summary.rename_axis("level").reset_index().assign(feature=field))
    pd.concat(grouped, ignore_index=True).to_csv(REPORTS / "eda_category_rates.csv", index=False)

    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
        counts = fit["Churn"].value_counts().reindex([0, 1])
        bars = axes[0, 0].bar(["Stayed", "Churned"], counts, color=[NAVY, ORANGE], width=0.6)
        axes[0, 0].bar_label(bars, padding=3)
        axes[0, 0].set(ylim=(0, counts.max() * 1.15), title="Target balance", ylabel="Customers")
        for ax, field, label in zip(
            [axes[0, 1], axes[1, 0]],
            ["tenure", "MonthlyCharges"], ["Tenure (months)", "Monthly charges (USD)"],
            strict=True,
        ):
            for target, color, name in [(0, NAVY, "Stayed"), (1, ORANGE, "Churned")]:
                ax.hist(fit.loc[fit["Churn"].eq(target), field], bins=range(
                    0 if field == "tenure" else 15, 80 if field == "tenure" else 126, 5,
                ), density=True, histtype="step", linewidth=2, color=color, label=name)
            ax.set(title=f"{label} by outcome", xlabel=label, ylabel="Density")
            ax.legend(frameon=False)
        contracts = grouped[0]
        bars = axes[1, 1].barh(contracts["level"], contracts["rate"] * 100, color=TEAL)
        axes[1, 1].invert_yaxis()
        axes[1, 1].bar_label(bars, fmt="%.1f%%", padding=3)
        axes[1, 1].set(xlim=(0, 55), title="Churn by contract", xlabel="Observed churn (%)")
        fig.suptitle("Exploratory analysis · fit partition", fontsize=16, fontweight="bold")
        save(fig, FIGURES / "eda.png")


if __name__ == "__main__":
    run()
