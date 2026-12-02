import numpy as np
import pandas as pd
import pytest

from churn.schema import ADDONS, FeatureEngineering, validate_profiles


@pytest.fixture
def profile():
    return pd.DataFrame([{
        "tenure": 8, "MonthlyCharges": 78.0, "Contract": "Month-to-month",
        "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
        "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
        **dict.fromkeys(ADDONS, "No"), "TechSupport": "Yes",
    }])


def test_engineered_columns_leave_input_unchanged(profile):
    cleaned = validate_profiles(profile)
    output = FeatureEngineering().fit_transform(cleaned)
    assert output.iloc[0]["new_customer"] == "Yes"
    assert output.iloc[0]["internet_addon_count"] == 1
    assert "new_customer" not in cleaned


@pytest.mark.parametrize(("column", "value", "message"), [
    ("tenure", -1, "tenure"), ("tenure", 2.5, "whole number"),
    ("MonthlyCharges", np.inf, "MonthlyCharges"), ("MonthlyCharges", pd.NA, "MonthlyCharges"),
    ("PaymentMethod", "Cash", "PaymentMethod"),
    ("MultipleLines", "No phone service", "agree with the phone service"),
    ("InternetService", "No", "agree with the internet service"),
    ("TechSupport", "No internet service", "TechSupport"),
])
def test_invalid_profile_is_rejected(profile, column, value, message):
    with pytest.raises(ValueError, match=message):
        validate_profiles(profile.assign(**{column: value}))


def test_missing_predictor_is_rejected(profile):
    with pytest.raises(ValueError, match="MonthlyCharges"):
        validate_profiles(profile.drop(columns="MonthlyCharges"))


def test_service_absence_is_a_valid_category(profile):
    disconnected = profile.assign(
        PhoneService="No", MultipleLines="No phone service", InternetService="No",
        **dict.fromkeys(ADDONS, "No internet service"),
    )
    row = FeatureEngineering().fit_transform(validate_profiles(disconnected)).iloc[0]
    assert row["internet_addon_count"] == 0
