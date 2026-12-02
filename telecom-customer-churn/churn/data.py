"""Fetch the pinned IBM sample and produce deterministic stratified partitions."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import pandas as pd
from sklearn.model_selection import train_test_split

from churn.schema import validate_profiles

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "telco.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
ARTIFACTS = ROOT / "artifacts"
SOURCE = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "1fd6fd70906479be1712e64cfc0ea89f58466629/data/Telco-Customer-Churn.csv"
)
SHA256 = "16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91"
SEED = 42


def verify_source(payload: bytes) -> None:
    if sha256(payload).hexdigest() != SHA256:
        raise ValueError("CSV checksum differs from the pinned IBM sample.")


def download() -> Path:
    if DATA.exists():
        verify_source(DATA.read_bytes())
        return DATA
    with urlopen(SOURCE, timeout=30) as response:
        payload = response.read()
    verify_source(payload)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    temporary = DATA.with_suffix(".part")
    temporary.write_bytes(payload)
    temporary.replace(DATA)
    return DATA


def load_data() -> pd.DataFrame:
    verify_source(DATA.read_bytes())
    data = pd.read_csv(DATA)
    if data["customerID"].isna().any() or data["customerID"].duplicated().any():
        raise ValueError("Expected one row per nonmissing customer ID.")
    if not data["Churn"].isin(["Yes", "No"]).all():
        raise ValueError("Churn must be Yes or No for every row.")
    data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
    data["Churn"] = data["Churn"].map({"No": 0, "Yes": 1})
    validate_profiles(data)
    return data


@dataclass(frozen=True)
class Splits:
    fit: pd.DataFrame
    calibration: pd.DataFrame
    policy: pd.DataFrame
    test: pd.DataFrame


def make_splits(data: pd.DataFrame) -> Splits:
    development, test = train_test_split(
        data, test_size=0.20, stratify=data["Churn"], random_state=SEED,
    )
    fit, post_fit = train_test_split(
        development, test_size=0.25, stratify=development["Churn"], random_state=SEED + 1,
    )
    calibration, policy = train_test_split(
        post_fit, test_size=0.50, stratify=post_fit["Churn"], random_state=SEED + 2,
    )
    return Splits(fit, calibration, policy, test)


if __name__ == "__main__":
    print(download())
