import numpy as np
import pandas as pd
import pytest

from churn.data import make_splits, verify_source
from churn.evaluate import score_metrics
from churn.policy import NO_CONTACT, choose_threshold, policy_outcome


def test_partitions_are_reproducible_stratified_and_disjoint():
    data = pd.DataFrame({"Churn": np.tile([0, 0, 0, 1], 100)})
    partitions = make_splits(data)
    second = make_splits(data)
    assert [len(part) for part in vars(partitions).values()] == [240, 40, 40, 80]
    combined = []
    for first, repeated in zip(vars(partitions).values(), vars(second).values(), strict=True):
        assert first.index.equals(repeated.index)
        assert first["Churn"].mean() == pytest.approx(0.25)
        combined.extend(first.index)
    assert sorted(combined) == list(data.index)


def test_data_integrity_rejects_changed_csv():
    with pytest.raises(ValueError, match="checksum"):
        verify_source(b"some other CSV")


def test_policy_honors_budget_and_includes_threshold_ties():
    y = [1, 1, 0, 0, 0]
    scores = [0.9, 0.8, 0.4, 0.3, 0.1]
    threshold, swept = choose_threshold(y, scores)
    assert threshold == pytest.approx(0.9)
    assert swept.loc[swept["selected"], "within_capacity"].item()
    assert policy_outcome(y, scores, threshold)["value_usd"] == 30


def test_no_contact_when_all_eligible_policies_lose_money():
    threshold, _ = choose_threshold([0, 0, 0, 1, 0], [0.9, 0.8, 0.5, 0.2, 0.1])
    assert threshold == NO_CONTACT


def test_evaluation_confusion_and_ranking_metrics():
    report = score_metrics([0, 0, 1, 1], np.array([0.1, 0.2, 0.5, 0.9]), 0.6)
    assert [report[k] for k in ("tn", "fp", "fn", "tp")] == [2, 0, 1, 1]
    assert report["recall"] == 0.5
    assert report["average_precision"] == 1.0
    assert report["brier"] == pytest.approx(0.0775)
