"""Illustrative retention economics and threshold selection."""
import numpy as np
import pandas as pd

CONTACT_COST = 10
RETAINED_MARGIN = 200
INCREMENTAL_SAVE_RATE = 0.20
CONTACT_CAP = 0.30
BREAK_EVEN = CONTACT_COST / (RETAINED_MARGIN * INCREMENTAL_SAVE_RATE)
NO_CONTACT = 1.01
THRESHOLDS = tuple(sorted({*np.round(np.arange(0.05, 1.00, 0.01), 2), BREAK_EVEN, NO_CONTACT}))


def policy_outcome(y, scores, threshold):
    truth = np.asarray(y, dtype=bool)
    selected = np.asarray(scores) >= threshold
    contacts = int(selected.sum())
    true_positives = int((selected & truth).sum())
    false_positives = contacts - true_positives
    actual_positives = int(truth.sum())
    return {
        "threshold": float(threshold),
        "contacts": contacts,
        "contact_rate": contacts / len(truth),
        "true_positives": true_positives,
        "false_positives": false_positives,
        "precision": true_positives / contacts if contacts else 0.0,
        "recall": true_positives / actual_positives if actual_positives else np.nan,
        "value_usd": (
            true_positives * INCREMENTAL_SAVE_RATE * RETAINED_MARGIN
            - contacts * CONTACT_COST
        ),
    }


def choose_threshold(y, scores):
    table = pd.DataFrame(policy_outcome(y, scores, t) for t in THRESHOLDS)
    table["within_capacity"] = table["contact_rate"] <= CONTACT_CAP
    ranked = table.loc[table["within_capacity"]].sort_values(
        ["value_usd", "contacts", "threshold"], ascending=[False, True, False],
    )
    selected = float(ranked.iloc[0]["threshold"])
    table["selected"] = table["threshold"].eq(selected)
    return selected, table
