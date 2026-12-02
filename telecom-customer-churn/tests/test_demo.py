import json
from hashlib import sha256

import joblib
import pytest
from streamlit.testing.v1 import AppTest

from churn.data import ARTIFACTS, REPORTS, ROOT
from churn.explain import explain_prediction


def test_saved_pipeline_and_explanation_reconcile():
    artifact = ARTIFACTS / "churn_pipeline.joblib"
    manifest = json.loads((REPORTS / "evaluation_manifest.json").read_text())
    assert sha256(artifact.read_bytes()).hexdigest() == manifest["pipeline_sha256"]
    bundle = joblib.load(artifact)
    profile = bundle["background"].iloc[[0]]
    explanation = explain_prediction(bundle["model"], bundle["background"], profile)
    assert explanation.baseline + explanation.contributions.sum() == pytest.approx(
        explanation.probability, abs=1e-10,
    )
    assert explanation.baseline == pytest.approx(
        bundle["model"].predict_proba(bundle["background"])[:, 1].mean(), abs=1e-10,
    )


def test_streamlit_demo_scores_without_phone_or_internet():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    app.selectbox(key="phone").set_value("No")
    app.selectbox(key="internet").set_value("No")
    app.run()
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert app.metric[0].label == "Estimated churn probability"
    assert app.metric[0].value.endswith("%")
    assert len(app.get("imgs")) == 1
