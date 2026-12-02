"""Streamlit demo for scoring an illustrative telecom customer profile."""
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from churn.data import ARTIFACTS
from churn.explain import explain_prediction, plot_contributions
from churn.schema import ADDONS, CATEGORIES, YES_NO

FIELD_LABELS = {
    "OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
    "DeviceProtection": "Device protection", "TechSupport": "Technical support",
    "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies",
}


@st.cache_resource
def load_bundle(path, revision):
    return joblib.load(path)


def create_profile():
    account, connectivity = st.columns(2, gap="large")
    with account:
        st.subheader("Account and billing")
        tenure = st.number_input("Tenure (months)", 0, 72, 8, step=1)
        charge = st.number_input("Monthly charges (USD)", 18.0, 119.0, 78.0, step=0.05)
        contract = st.selectbox("Contract", CATEGORIES["Contract"])
        payment = st.selectbox("Payment method", CATEGORIES["PaymentMethod"])
        paperless = st.selectbox("Paperless billing", YES_NO, index=1)
    with connectivity:
        st.subheader("Services")
        phone = st.selectbox("Phone service", YES_NO, index=1, key="phone")
        lines = st.selectbox("Multiple lines", YES_NO) if phone == "Yes" else "No phone service"
        internet = st.selectbox("Internet service", CATEGORIES["InternetService"], index=1, key="internet")
        addons = {}
        if internet == "No":
            addons = dict.fromkeys(ADDONS, "No internet service")
        else:
            st.caption("Select active internet add-ons.")
            addon_columns = st.columns(2)
            for i, field in enumerate(ADDONS):
                with addon_columns[i % 2]:
                    addons[field] = "Yes" if st.checkbox(FIELD_LABELS[field]) else "No"
    return pd.DataFrame([{
        "tenure": tenure, "Contract": contract, "MonthlyCharges": charge,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "PhoneService": phone, "MultipleLines": lines, "InternetService": internet, **addons,
    }])


def main():
    st.set_page_config(page_title="Telecom Customer Churn", page_icon="📊", layout="wide")
    st.title("Telecom Customer Churn")
    st.markdown("Estimate churn risk and see what contributes to the score.")
    st.caption("Portfolio demo trained on IBM’s Telco Customer Churn sample dataset.")
    path = ARTIFACTS / "churn_pipeline.joblib"
    if not path.exists():
        st.error("The model artifact is missing. Run python -m churn.data and python -m churn.train.")
        return
    bundle = load_bundle(path, path.stat().st_mtime_ns)
    with st.container(border=True):
        profile = create_profile()
        if not st.button("Score customer", type="primary"):
            return
    try:
        explanation = explain_prediction(bundle["model"], bundle["background"], profile)
    except ValueError as error:
        st.error(str(error))
        return

    threshold = bundle["metadata"]["threshold"]
    st.subheader("Risk assessment")
    with st.container(border=True):
        risk, cutoff, decision = st.columns(3)
        risk.metric("Estimated churn probability", f"{explanation.probability:.1%}")
        cutoff.metric("Demo contact cutoff", f"{threshold:.0%}")
        decision.metric("Retention priority", "Contact" if explanation.probability >= threshold else "Below cutoff")
        st.caption("The cutoff uses illustrative contact economics and staffing capacity.")
    st.subheader("What moved this score")
    st.markdown(
        f"The training reference profiles average **{explanation.baseline:.1%}** predicted risk. "
        "The signed SHAP contributions add to that baseline to produce this profile’s score."
    )
    fig = plot_contributions(explanation)
    st.pyplot(fig, width="content")
    plt.close(fig)
    st.caption("SHAP describes the model’s associations. The effect of a retention offer is unknown.")


if __name__ == "__main__":
    main()
