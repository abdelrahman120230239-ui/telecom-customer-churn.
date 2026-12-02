"""Exact SHAP for six groups of raw features, in calibrated probability units."""
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from churn.plots import ORANGE, STYLE, TEAL
from churn.schema import FEATURES, GROUPS, validate_profiles


@dataclass(frozen=True)
class Explanation:
    probability: float
    baseline: float
    contributions: pd.Series


def explain_prediction(model, background, profile):
    """Use one common training background for all 64 feature coalitions.

    A coalition keeps the customer's values for the named groups and averages
    model scores over reference rows for the other groups. SHAP decomposes the
    change from the training reference mean to the individual probability.
    """
    clean = validate_profiles(profile)
    if len(clean) != 1:
        raise ValueError("Explain exactly one customer profile at a time.")
    width = len(GROUPS)
    reference_rows = len(background)
    customer = clean.iloc[0]

    def coalition_probability(switches):
        masks = np.asarray(switches, dtype=bool)
        values = {}
        for i, columns in enumerate(GROUPS.values()):
            include = np.repeat(masks[:, i], reference_rows)
            for field in columns:
                reference = np.tile(background[field].to_numpy(), len(masks))
                values[field] = np.where(include, customer[field], reference)
        mixed = pd.DataFrame(values, columns=list(FEATURES))
        probabilities = model.predict_proba(mixed)[:, 1]
        return probabilities.reshape(len(masks), reference_rows).mean(axis=1)

    explainer = shap.ExactExplainer(
        coalition_probability, np.zeros((1, width)), feature_names=list(GROUPS),
    )
    result = explainer(np.ones((1, width)), silent=True)[0]
    contributions = pd.Series(result.values, index=list(GROUPS), name="shap_value")
    probability = float(model.predict_proba(clean)[:, 1][0])
    return Explanation(probability, float(result.base_values), contributions)


def plot_contributions(explanation):
    values = explanation.contributions.sort_values(key=lambda series: series.abs()) * 100
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(6.4, 3.3), layout="constrained")
        bars = ax.barh(values.index, values, color=np.where(values >= 0, ORANGE, TEAL), height=0.63)
        bound = max(2, float(values.abs().max()) * 1.30)
        ax.set(xlim=(-bound, bound), xlabel="Contribution to churn risk (percentage points)")
        ax.axvline(0, color="#8695a4", linewidth=0.8)
        ax.bar_label(bars, labels=[f"{value:+.1f}" for value in values], padding=3, fontsize=9)
        ax.grid(axis="x", zorder=0, alpha=0.5)
        ax.set_axisbelow(True)
        return fig
