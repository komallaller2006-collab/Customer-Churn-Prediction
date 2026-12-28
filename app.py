import pickle
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
import shap
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "churn_model.pkl"
DATA_PATH = BASE_DIR / "data" / "raw" / "Telco_customer_churn.csv"

st.set_page_config(
    page_title="Churn Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
)

st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        background: rgba(49, 51, 63, 0.08);
        border: 1px solid rgba(49, 51, 63, 0.12);
        border-radius: 12px;
        padding: 14px;
    }
    .block-container {padding-top: 2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model() -> Any:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run: python src/main.py"
        )
    with MODEL_PATH.open("rb") as model_file:
        return pickle.load(model_file)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


try:
    model_bundle = load_model()
    if isinstance(model_bundle, dict):
        model = cast(Any, model_bundle["model"])
    else:
        model = cast(Any, model_bundle)
except Exception as exc:
    st.error(f"Unable to load the model: {exc}")
    st.stop()

metrics = model_bundle.get("metrics") if isinstance(model_bundle, dict) else None

st.title("📊 Customer Churn Intelligence")
st.caption("Predict churn risk, understand model performance, and explain decisions.")

overview_tab, prediction_tab, insights_tab = st.tabs(
    ["Overview", "Churn Prediction", "Model Insights"]
)

with overview_tab:
    st.subheader("Business Overview")
    df = load_dataset()
    total_customers = len(df)
    churned = int(df["Churn Label"].eq("Yes").sum())
    retained = total_customers - churned
    churn_rate = churned / total_customers

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Total Customers", f"{total_customers:,}")
    kpi2.metric("Churned Customers", f"{churned:,}")
    kpi3.metric("Retained Customers", f"{retained:,}")
    kpi4.metric("Churn Rate", f"{churn_rate:.2%}")

    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.subheader("Churn Distribution")
        distribution = df["Churn Label"].value_counts().rename_axis("Status").reset_index(
            name="Customers"
        )
        st.bar_chart(distribution.set_index("Status"))

    with chart_right:
        st.subheader("Contract vs Churn")
        contract_churn = (
            df.groupby(["Contract", "Churn Label"])
            .size()
            .reset_index(name="Customers")
        )
        pivot = contract_churn.pivot(
            index="Contract",
            columns="Churn Label",
            values="Customers",
        ).fillna(0)
        st.bar_chart(pivot)

    st.subheader("Model Snapshot")
    if metrics:
        snapshot = st.columns(5)
        for column, (label, key) in zip(
            snapshot,
            [
                ("Accuracy", "accuracy"),
                ("Precision", "precision"),
                ("Recall", "recall"),
                ("F1 Score", "f1"),
                ("ROC-AUC", "roc_auc"),
            ],
        ):
            column.metric(label, f"{metrics[key]:.2%}")
        st.caption(f"Evaluation set: {metrics['test_samples']:,} customers")

with prediction_tab:
    st.subheader("Customer Profile")
    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Partner", ["No", "Yes"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.number_input("Customer Tenure (Months)", 0, 72, 12)
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox(
            "Multiple Lines", ["No", "Yes", "No phone service"]
        )
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox(
            "Online Security", ["Yes", "No", "No internet service"]
        )
        online_backup = st.selectbox(
            "Online Backup", ["Yes", "No", "No internet service"]
        )

    with col2:
        device_protection = st.selectbox(
            "Device Protection", ["Yes", "No", "No internet service"]
        )
        tech_support = st.selectbox(
            "Tech Support", ["Yes", "No", "No internet service"]
        )
        streaming_tv = st.selectbox(
            "Streaming TV", ["Yes", "No", "No internet service"]
        )
        streaming_movies = st.selectbox(
            "Streaming Movies", ["Yes", "No", "No internet service"]
        )
        contract = st.selectbox(
            "Contract Type", ["Month-to-month", "One year", "Two year"]
        )
        paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input(
            "Monthly Charges", min_value=0.0, max_value=500.0, value=70.0
        )
        total_charges = st.number_input(
            "Total Charges", min_value=0.0, max_value=100000.0, value=1000.0
        )

    if st.button("Analyze Customer", type="primary", use_container_width=True):
        input_data = pd.DataFrame(
            {
                "Gender": [gender],
                "Senior Citizen": [senior_citizen],
                "Partner": [partner],
                "Dependents": [dependents],
                "Tenure Months": [tenure],
                "Phone Service": [phone_service],
                "Multiple Lines": [multiple_lines],
                "Internet Service": [internet],
                "Online Security": [online_security],
                "Online Backup": [online_backup],
                "Device Protection": [device_protection],
                "Tech Support": [tech_support],
                "Streaming TV": [streaming_tv],
                "Streaming Movies": [streaming_movies],
                "Contract": [contract],
                "Paperless Billing": [paperless_billing],
                "Payment Method": [payment],
                "Monthly Charges": [monthly_charges],
                "Total Charges": [total_charges],
            }
        )

        prediction = model.predict(input_data)
        probability = float(model.predict_proba(input_data)[0][1])

        if probability >= 0.70:
            risk_level = "High"
            risk_color = "error"
        elif probability >= 0.40:
            risk_level = "Medium"
            risk_color = "warning"
        else:
            risk_level = "Low"
            risk_color = "success"

        st.divider()
        result1, result2 = st.columns([1, 2])
        with result1:
            st.metric("Churn Probability", f"{probability:.2%}")
            st.metric("Risk Level", risk_level)

        with result2:
            if risk_color == "error":
                st.error("This customer is at high risk of churning.")
            elif risk_color == "warning":
                st.warning("This customer may need proactive retention.")
            else:
                st.success("This customer has a low churn risk.")

            st.progress(min(max(probability, 0.0), 1.0))
            if risk_level == "High":
                st.info(
                    "Recommended action: Offer a renewal discount, personalized support, "
                    "and a priority retention outreach."
                )
            elif risk_level == "Medium":
                st.info(
                    "Recommended action: Review service satisfaction and offer a targeted "
                    "upgrade or loyalty incentive."
                )
            else:
                st.info(
                    "Recommended action: Maintain engagement and monitor usage regularly."
                )

        st.subheader("Prediction Explanation")
        try:
            preprocessor = model.named_steps["preprocessor"]
            classifier = model.named_steps["classifier"]
            transformed_input = preprocessor.transform(input_data)
            if hasattr(transformed_input, "toarray"):
                transformed_input = transformed_input.toarray()

            background = (
                model_bundle["background"]
                if isinstance(model_bundle, dict) and "background" in model_bundle
                else transformed_input
            )
            explainer = shap.LinearExplainer(classifier, background)
            shap_values = np.asarray(explainer.shap_values(transformed_input))
            if shap_values.ndim == 3:
                shap_values = shap_values[:, :, 1]
            values = shap_values.reshape(-1)

            feature_names = preprocessor.get_feature_names_out().tolist()
            explanation = pd.DataFrame(
                {"Feature": feature_names, "SHAP impact": values}
            )
            explanation["Impact"] = np.where(
                explanation["SHAP impact"] >= 0,
                "Increases churn",
                "Decreases churn",
            )
            explanation = explanation.reindex(
                explanation["SHAP impact"].abs().sort_values(ascending=False).index
            ).head(8)

            st.caption("Top factors affecting this customer's prediction")
            st.dataframe(
                explanation[["Feature", "Impact", "SHAP impact"]],
                hide_index=True,
                use_container_width=True,
            )
            st.bar_chart(explanation.set_index("Feature")["SHAP impact"])
        except Exception as exc:
            st.warning(f"SHAP explanation is unavailable: {exc}")

with insights_tab:
    st.subheader("Model Performance")
    if not metrics:
        st.warning("No evaluation metrics found. Retrain the model with src/main.py.")
    else:
        metric_columns = st.columns(5)
        for column, (label, key) in zip(
            metric_columns,
            [
                ("Accuracy", "accuracy"),
                ("Precision", "precision"),
                ("Recall", "recall"),
                ("F1 Score", "f1"),
                ("ROC-AUC", "roc_auc"),
            ],
        ):
            column.metric(label, f"{metrics[key]:.2%}")
        st.caption(f"Evaluated on {metrics['test_samples']:,} test customers")

        chart_left, chart_right = st.columns(2)
        with chart_left:
            st.subheader("Confusion Matrix")
            cm = np.asarray(metrics["confusion_matrix"])
            confusion_df = pd.DataFrame(
                cm,
                index=["Actual: No", "Actual: Yes"],
                columns=["Predicted: No", "Predicted: Yes"],
            )
            st.dataframe(confusion_df, use_container_width=True)

        with chart_right:
            st.subheader("ROC Curve")
            roc_df = pd.DataFrame(
                {
                    "False Positive Rate": metrics["roc_fpr"],
                    "True Positive Rate": metrics["roc_tpr"],
                }
            ).set_index("False Positive Rate")
            st.line_chart(roc_df)

        st.subheader("Precision-Recall Curve")
        pr_df = pd.DataFrame(
            {
                "Recall": metrics["pr_recall"],
                "Precision": metrics["pr_precision"],
            }
        ).set_index("Recall")
        st.line_chart(pr_df)
