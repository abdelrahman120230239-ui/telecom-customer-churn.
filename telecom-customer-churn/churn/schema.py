"""Shared input contract and row-level feature engineering."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ADDONS = (
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies",
)
YES_NO = ("No", "Yes")
CATEGORIES = {
    "Contract": ("Month-to-month", "One year", "Two year"),
    "PaperlessBilling": YES_NO,
    "PaymentMethod": (
        "Electronic check", "Mailed check", "Bank transfer (automatic)",
        "Credit card (automatic)",
    ),
    "PhoneService": YES_NO,
    "MultipleLines": ("No", "Yes", "No phone service"),
    "InternetService": ("DSL", "Fiber optic", "No"),
    **{field: (*YES_NO, "No internet service") for field in ADDONS},
}
GROUPS = {
    "Tenure": ("tenure",),
    "Contract": ("Contract",),
    "Monthly charges": ("MonthlyCharges",),
    "Billing preferences": ("PaperlessBilling", "PaymentMethod"),
    "Phone services": ("PhoneService", "MultipleLines"),
    "Internet and add-ons": ("InternetService", *ADDONS),
}
FEATURES = tuple(column for columns in GROUPS.values() for column in columns)
NUMERIC = ("tenure", "MonthlyCharges", "internet_addon_count")
CATEGORICAL = (*CATEGORIES, "new_customer")


def validate_profiles(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate complete customer profiles before scoring."""
    if frame.empty or frame.columns.has_duplicates:
        raise ValueError("Supply at least one profile with unique column names.")
    missing = set(FEATURES).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing fields: {', '.join(sorted(missing))}")
    clean = frame.loc[:, list(FEATURES)].copy()
    for field in ("tenure", "MonthlyCharges"):
        values = pd.to_numeric(clean[field], errors="coerce")
        if values.isna().any() or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{field} must contain finite, nonnegative numbers.")
        if field == "tenure" and (values % 1 != 0).any():
            raise ValueError("tenure must be a whole number of months.")
        clean[field] = values
    for field, allowed in CATEGORIES.items():
        if not clean[field].isin(allowed).all():
            raise ValueError(f"{field} must be one of: {', '.join(allowed)}.")
    if clean["PhoneService"].eq("No").ne(clean["MultipleLines"].eq("No phone service")).any():
        raise ValueError("Multiple lines must agree with the phone service selection.")
    no_internet = clean["InternetService"].eq("No")
    for field in ADDONS:
        if no_internet.ne(clean[field].eq("No internet service")).any():
            raise ValueError(f"{field} must agree with the internet service selection.")
    return clean


class FeatureEngineering(TransformerMixin, BaseEstimator):
    """Add an onboarding indicator and the number of active internet add-ons."""

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        engineered = X.copy()
        engineered["new_customer"] = np.where(engineered["tenure"].lt(12), "Yes", "No")
        engineered["internet_addon_count"] = engineered.loc[:, list(ADDONS)].eq("Yes").sum(axis=1)
        return engineered
