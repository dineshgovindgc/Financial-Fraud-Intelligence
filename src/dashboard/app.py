
from pathlib import Path
import json
import numpy as np
import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "features"
REPORT_PATH = ROOT / "reports" / "model_evaluation" / "model_comparison.json"

st.set_page_config(
    page_title="Fraud Intelligence",
    page_icon="🔎",
    layout="wide",
)

st.title("Financial Fraud Intelligence")
st.caption("Transaction risk analytics and machine-learning evaluation")

@st.cache_data(show_spinner="Loading transaction data...")
def load_data():
    files = sorted(DATA_DIR.glob("paysim_part_*.parquet"))

    if not files:
        raise FileNotFoundError(
            f"No Parquet files found in {DATA_DIR}"
        )

    # Load a bounded sample from each file to keep dashboard memory use low.
    frames = []
    for file in files:
        df = pd.read_parquet(file)
        n = min(len(df), 15000)
        if len(df) > n:
            df = df.sample(n=n, random_state=42)
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


@st.cache_data
def load_model_report():
    if not REPORT_PATH.exists():
        return None
    with open(REPORT_PATH) as f:
        return json.load(f)


try:
    data = load_data()
except Exception as exc:
    st.error(f"Unable to load transaction data: {exc}")
    st.stop()

report = load_model_report()

# Sidebar filters
st.sidebar.header("Filters")

transaction_types = sorted(data["type"].dropna().unique().tolist())
selected_types = st.sidebar.multiselect(
    "Transaction type",
    transaction_types,
    default=transaction_types,
)

fraud_options = {
    "All transactions": None,
    "Legitimate": 0,
    "Fraud": 1,
}
selected_fraud = st.sidebar.selectbox(
    "Transaction label",
    list(fraud_options.keys()),
)

filtered = data[data["type"].isin(selected_types)].copy()

if fraud_options[selected_fraud] is not None:
    filtered = filtered[
        filtered["isFraud"] == fraud_options[selected_fraud]
    ]

if filtered.empty:
    st.warning("No transactions match these filters.")
    st.stop()

# KPI metrics reflect the loaded sample, not the entire dataset.
total = len(filtered)
fraud_count = int(filtered["isFraud"].sum())
fraud_rate = 100 * fraud_count / total if total else 0
total_amount = filtered["amount"].sum()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Sampled transactions", f"{total:,}")
c2.metric("Fraud cases in sample", f"{fraud_count:,}")
c3.metric("Fraud rate in sample", f"{fraud_rate:.3f}%")
c4.metric("Sample transaction amount", f"{total_amount:,.2f}")

st.info(
    "This dashboard uses a sample of up to 15,000 rows per Parquet file. "
    "KPIs and charts describe this sample, not the full dataset. "
    "The fraud label is the known dataset label, not a model prediction."
)

st.divider()

left, right = st.columns(2)

with left:
    st.subheader("Transactions by type")
    type_counts = (
        filtered.groupby("type")
        .size()
        .reset_index(name="transactions")
        .sort_values("transactions", ascending=False)
    )
    fig = px.bar(
        type_counts,
        x="type",
        y="transactions",
        title="Sample volume by transaction type",
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Fraud cases by type")
    fraud_by_type = (
        filtered.groupby("type")["isFraud"]
        .agg(["sum", "count"])
        .reset_index()
        .rename(columns={"sum": "fraud cases", "count": "transactions"})
    )
    fig = px.bar(
        fraud_by_type,
        x="type",
        y="fraud cases",
        title="Known fraud cases in the sample",
    )
    st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)

with left:
    st.subheader("Transaction amounts")
    fig = px.histogram(
        filtered,
        x="log_amount",
        color=filtered["isFraud"].astype(str),
        nbins=45,
        barmode="overlay",
        opacity=0.7,
        labels={"color": "Known fraud label", "log amount": "Log transaction amount"},
        title="Log transaction amount by label",
    )
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.subheader("Fraud over time")
    fraud_timeline = (
        filtered.groupby("step")["isFraud"]
        .agg(["sum", "count"])
        .reset_index()
        .rename(columns={"sum": "fraud_cases", "count": "transactions"})
    )
    fig = px.line(
        fraud_timeline,
        x="step",
        y="fraud_cases",
        title="Known fraud cases by time step",
    )
    st.plotly_chart(fig, use_container_width=True)

st.divider()

st.subheader("Model comparison")

if report and report.get("models"):
    metrics = pd.DataFrame(report["models"])
    display_columns = [
        col for col in [
            "model", "precision", "recall", "f1_score", "pr_auc", "roc_auc"
        ] if col in metrics.columns
    ]
    st.dataframe(
        metrics[display_columns].style.format(
            {c: "{:.4f}" for c in display_columns if c != "model"}
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Model metrics were computed on the sampled test set. "
        "Compare results with the original fraud prevalence before "
        "interpreting precision as a real-world estimate."
    )

    if "best_model_by_pr_auc" in report:
        st.write(
            "Best model by sampled-test PR-AUC:",
            f"**{report['best_model_by_pr_auc']}**",
        )
else:
    st.warning("Model comparison report not found. Train the models first.")

st.divider()

st.subheader("Transaction explorer")

display_cols = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "newbalanceOrig",
    "origin_balance_error",
    "destination_balance_error",
    "isFraud",
]

display_cols = [c for c in display_cols if c in filtered.columns]

st.dataframe(
    filtered[display_cols].sort_values("amount", ascending=False).head(200),
    use_container_width=True,
    hide_index=True,
)

csv = filtered[display_cols].head(5000).to_csv(index=False).encode("utf-8")
st.download_button(
    "Download filtered sample as CSV",
    data=csv,
    file_name="fraud_transaction_sample.csv",
    mime="text/csv",
)

st.caption(
    "Educational analytics project. A high transaction amount or unusual "
    "balance pattern alone does not establish fraud."
)


# ============================================================
# Interactive Fraud Prediction Panel
# ============================================================

MODEL_PATH = ROOT / "models" / "random_forest.joblib"


@st.cache_resource
def load_prediction_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )
    return joblib.load(MODEL_PATH)


st.divider()
st.header("🔎 Interactive Transaction Fraud Prediction")
st.write(
    "Enter transaction details to evaluate the transaction "
    "using your trained Random Forest model."
)

with st.form("fraud_prediction_form"):
    st.subheader("Transaction details")

    col1, col2 = st.columns(2)

    with col1:
        transaction_type = st.selectbox(
            "Transaction type",
            ["CASH_OUT", "TRANSFER", "PAYMENT", "CASH_IN", "DEBIT"],
        )

        step = st.number_input(
            "Time step",
            min_value=1,
            max_value=100000,
            value=100,
            step=1,
        )

        amount = st.number_input(
            "Transaction amount",
            min_value=0.0,
            value=10000.0,
            step=100.0,
        )

        oldbalance_org = st.number_input(
            "Sender's balance before transaction",
            min_value=0.0,
            value=15000.0,
            step=100.0,
        )

        newbalance_orig = st.number_input(
            "Sender's balance after transaction",
            min_value=0.0,
            value=5000.0,
            step=100.0,
        )

    with col2:
        oldbalance_dest = st.number_input(
            "Receiver's balance before transaction",
            min_value=0.0,
            value=20000.0,
            step=100.0,
        )

        newbalance_dest = st.number_input(
            "Receiver's balance after transaction",
            min_value=0.0,
            value=30000.0,
            step=100.0,
        )

        threshold = st.slider(
            "Decision threshold (experimental)",
            min_value=0.05,
            max_value=0.95,
            value=0.50,
            step=0.05,
            help=(
                "Lower thresholds flag more transactions. "
                "Calibrate this threshold using validation data "
                "before real-world use."
            ),
        )

    submitted = st.form_submit_button(
        "Analyze Transaction",
        type="primary",
        use_container_width=True,
    )


if submitted:
    if amount <= 0:
        st.warning(
            "Enter an amount greater than zero for this demo."
        )
    else:
        try:
            model = load_prediction_model()

            # Create the same engineered features used in training.
            origin_balance_error = (
                oldbalance_org - amount - newbalance_orig
            )

            destination_balance_error = (
                oldbalance_dest + amount - newbalance_dest
            )

            amount_to_origin_balance = (
                amount / max(oldbalance_org, 1.0)
            )

            origin_balance_zero_after = (
                newbalance_orig == 0
            )

            destination_balance_unchanged = (
                oldbalance_dest == newbalance_dest
            )

            log_amount = np.log1p(amount)

            # Column names must match the training features.
            prediction_input = pd.DataFrame([{
                "step": int(step),
                "type": transaction_type,
                "amount": amount,
                "oldbalanceOrg": oldbalance_org,
                "newbalanceOrig": newbalance_orig,
                "oldbalanceDest": oldbalance_dest,
                "newbalanceDest": newbalance_dest,
                "origin_balance_error": origin_balance_error,
                "destination_balance_error": destination_balance_error,
                "amount_to_origin_balance": amount_to_origin_balance,
                "origin_balance_zero_after": origin_balance_zero_after,
                "destination_balance_unchanged": destination_balance_unchanged,
                "log_amount": log_amount,
            }])

            # Get the probability corresponding to fraud label 1.
            probabilities = model.predict_proba(prediction_input)[0]
            classes = list(model.classes_)

            if 1 not in classes:
                raise ValueError(
                    "The trained model does not contain fraud class 1."
                )

            fraud_score = float(probabilities[classes.index(1)])
            predicted_fraud = fraud_score >= threshold

            st.subheader("Prediction result")

            result_col1, result_col2 = st.columns(2)

            with result_col1:
                if predicted_fraud:
                    st.error("⚠️ Potential Fraud")
                else:
                    st.success("Likely Legitimate")

                st.metric(
                    "Model fraud score",
                    f"{fraud_score:.2%}",
                )

            with result_col2:
                st.metric(
                    "Decision threshold",
                    f"{threshold:.0%}",
                )

                st.progress(
                    max(0.0, min(1.0, fraud_score))
                )

            st.caption(
                "This score is produced by the trained model and is "
                "not necessarily a calibrated real-world fraud probability. "
                "This educational demo does not make banking decisions."
            )

            with st.expander("View engineered transaction features"):
                st.dataframe(
                    prediction_input,
                    use_container_width=True,
                    hide_index=True,
                )

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.info(
                "Check that the model file exists and that the input "
                "feature names match those used during training."
            )
