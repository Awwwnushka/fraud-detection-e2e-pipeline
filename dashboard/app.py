"""
Fintech Fraud Intelligence Dashboard
====================================
A live fraud scoring and explainability dashboard built on top of a
LightGBM model trained on the IEEE-CIS Fraud Detection dataset.

Run locally:
    streamlit run dashboard/app.py

Deploy:
    Push to GitHub → connect repo at share.streamlit.io
"""

import json
import pickle
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import lightgbm as lgb
import shap
import matplotlib.pyplot as plt

# ── Page config ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Intelligence Dashboard",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Paths ────────────────────────────────────────────────────────────────
ARTIFACTS_DIR = Path("artifacts")

# ── Cached loaders ───────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return lgb.Booster(model_file=str(ARTIFACTS_DIR / "fraud_lgbm_model.txt"))

@st.cache_resource
def load_encoders():
    with open(ARTIFACTS_DIR / "label_encoders.pkl", "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_feature_cols():
    with open(ARTIFACTS_DIR / "feature_cols.json", "r") as f:
        return json.load(f)

@st.cache_data
def load_metrics():
    with open(ARTIFACTS_DIR / "metrics.json", "r") as f:
        return json.load(f)

@st.cache_data
def load_shap_data():
    shap_vals = pd.read_parquet(ARTIFACTS_DIR / "shap_values_sample.parquet")
    x_shap   = pd.read_parquet(ARTIFACTS_DIR / "X_shap_sample.parquet")
    with open(ARTIFACTS_DIR / "shap_expected_value.json", "r") as f:
        expected = json.load(f)["expected_value"]
    return shap_vals, x_shap, expected

# Load everything once
try:
    model         = load_model()
    encoders      = load_encoders()
    feature_cols  = load_feature_cols()
    metrics       = load_metrics()
    shap_vals_df, x_shap_df, base_value = load_shap_data()
except FileNotFoundError as e:
    st.error(f"Missing artifact file: {e}")
    st.info(
        "Download these files from your Databricks Volume "
        "`/Volumes/workspace/default/fraud_outputs/` and place them in "
        "a folder called `artifacts/` next to this app."
    )
    st.stop()

# ── Sidebar navigation ───────────────────────────────────────────────────
st.sidebar.title("🔒 Fraud Intelligence")
st.sidebar.markdown("**LightGBM + SHAP**")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["📊 Model Performance", "⚡ Live Risk Scorer", "🧠 SHAP Explainability", "📖 About the Project"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Built with:** Databricks · Delta Lake · LightGBM · SHAP · Streamlit")
st.sidebar.markdown(
    "[GitHub](https://github.com/yourusername/fintech-fraud-intelligence) · "
    "[Medium](#)"
)

# ═══════════════════════════════════════════════════════════════════════════
# PAGE 1: MODEL PERFORMANCE
# ═══════════════════════════════════════════════════════════════════════════
if page == "📊 Model Performance":

    st.title("Fraud Detection Model Performance")
    st.markdown(
        "End-to-end pipeline: raw transaction data → medallion lakehouse → "
        "LightGBM model → live scoring + explainability."
    )
    st.markdown("---")

    # ── Headline metrics ─────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)

    auc_roc = metrics["auc_roc"]
    auc_pr  = metrics["auc_pr"]
    recall_03 = metrics["threshold_03"]["recall"]
    precision_03 = metrics["threshold_03"]["precision"]

    col1.metric("AUC-ROC", f"{auc_roc:.4f}", "Strong (>0.85)")
    col2.metric("AUC-PR", f"{auc_pr:.4f}", f"{auc_pr/0.035:.1f}× baseline")
    col3.metric("Recall @ 0.3", f"{recall_03*100:.1f}%", "Fraud caught")
    col4.metric("Precision @ 0.3", f"{precision_03*100:.1f}%", "When we flag")

    st.markdown("---")

    # ── Performance plots ────────────────────────────────────────────────
    st.subheader("Model Performance Curves")

    col_a, col_b = st.columns(2)
    with col_a:
        st.image(
            str(ARTIFACTS_DIR / "roc_pr_curves.png"),
            caption="ROC and Precision-Recall curves on validation set"
        )

    with col_b:
        st.image(
            str(ARTIFACTS_DIR / "feature_importance.png"),
            caption="Top 20 features by LightGBM gain importance"
        )

    st.markdown("---")

    # ── Honest interpretation ────────────────────────────────────────────
    st.subheader("What These Numbers Mean")

    interp_col1, interp_col2 = st.columns(2)
    with interp_col1:
        st.markdown(
            f"""
            **AUC-ROC of {auc_roc:.3f}** means the model can correctly rank a
            random fraud transaction higher than a random legitimate one
            **{auc_roc*100:.0f}% of the time**. Production fraud systems at
            major fintechs typically score 0.88–0.94 — this model is in that range.

            **AUC-PR of {auc_pr:.3f}** matters more than AUC-ROC for fraud because
            the data is imbalanced (3.5% fraud). The baseline AUC-PR would be 0.035 —
            this model is **{auc_pr/0.035:.1f}× better than guessing**.
            """
        )
    with interp_col2:
        st.markdown(
            f"""
            **At threshold 0.3** the model catches **{recall_03*100:.1f}%
            of all fraud cases** with **{precision_03*100:.1f}% precision** —
            meaning when we flag a transaction, we're right
            {precision_03*100:.0f}% of the time.

            **Why threshold 0.3 and not 0.5?** For fraud detection, recall matters
            more than precision. A flagged legitimate transaction gets reviewed
            and unblocked. A missed fraud costs the business money.
            """
        )

# ═══════════════════════════════════════════════════════════════════════════
# PAGE 2: LIVE RISK SCORER
# ═══════════════════════════════════════════════════════════════════════════
elif page == "⚡ Live Risk Scorer":

    st.title("⚡ Live Transaction Risk Scorer")
    st.markdown(
        "Enter transaction details below to get a real-time fraud risk score "
        "along with an explanation of what drove the prediction."
    )
    st.markdown("---")

    # ── Input form ───────────────────────────────────────────────────────
    st.subheader("Transaction Details")

    col1, col2, col3 = st.columns(3)
    with col1:
        amount = st.number_input(
            "Transaction Amount (USD)",
            min_value=0.01, max_value=50000.0,
            value=125.50, step=10.0
        )
        product_cd = st.selectbox(
            "Product Type",
            ["W (Physical goods)", "C (Credit/Financial)",
             "H (Services)", "S (Subscriptions)", "R (Refills/Digital)"]
        )
        tx_hour = st.slider("Hour of Day", 0, 23, 14)

    with col2:
        card_network = st.selectbox(
            "Card Network",
            ["visa", "mastercard", "american express", "discover", "unknown"]
        )
        card_type = st.selectbox("Card Type", ["debit", "credit", "unknown"])
        email_category = st.selectbox(
            "Email Provider Type",
            ["major", "minor", "unknown"],
            help="Major = gmail/yahoo/outlook etc. Minor = lesser-known providers."
        )

    with col3:
        has_identity = st.selectbox(
            "Identity Data Available?",
            ["Yes", "No"]
        )
        dist1 = st.number_input(
            "Distance from billing address (km)",
            min_value=0, max_value=2000, value=20
        )
        is_new_card = st.selectbox(
            "New card on network? (<30 days)",
            ["No", "Yes"]
        )

    # ── Score button ─────────────────────────────────────────────────────
    if st.button("🎯 Score This Transaction", type="primary", use_container_width=True):

        # Build feature vector matching training schema
        product_letter = product_cd.split(" ")[0]
        tx_data = {col: 0 for col in feature_cols}

        # Map UI inputs to features
        tx_data["TransactionAmt"]      = amount
        tx_data["tx_hour"]             = tx_hour
        tx_data["tx_day_of_week"]      = 2  # default Wed
        tx_data["is_night_tx"]         = 1 if 0 <= tx_hour <= 5 else 0
        tx_data["has_identity_flag"]   = 1 if has_identity == "Yes" else 0
        tx_data["is_high_value"]       = 1 if amount > 1000 else 0
        tx_data["is_micro_tx"]         = 1 if amount < 10 else 0
        tx_data["dist1_clean"]         = dist1
        tx_data["is_high_distance"]    = 1 if dist1 > 300 else 0
        tx_data["is_new_card"]         = 1 if is_new_card == "Yes" else 0
        tx_data["d1_days_on_network"]  = 10 if is_new_card == "Yes" else 200
        tx_data["d15_days_since_last_tx"] = 7

        # Velocity features — assume average behaviour
        tx_data["card_tx_count"]   = 25
        tx_data["card_avg_amt"]    = max(amount * 0.4, 50)
        tx_data["card_std_amt"]    = 30
        tx_data["card_max_amt"]    = max(amount, 200)
        tx_data["card_min_amt"]    = 10
        tx_data["card_amt_range"]  = tx_data["card_max_amt"] - tx_data["card_min_amt"]
        tx_data["amt_vs_avg_ratio"]= amount / (tx_data["card_avg_amt"] + 0.01)
        tx_data["is_card_max_tx"]  = 1 if amount >= tx_data["card_max_amt"] else 0

        # M features — assume mostly good
        tx_data["m_match_count"] = 5
        tx_data["m_fail_count"]  = 1
        tx_data["m_fail_ratio"]  = 1 / 6

        # Categoricals — encode with fitted encoders
        def safe_encode(encoder, value):
            value = str(value)
            if value in encoder.classes_:
                return int(encoder.transform([value])[0])
            return 0

        if "ProductCD" in encoders:
            tx_data["ProductCD"] = safe_encode(encoders["ProductCD"], product_letter)
        if "card4" in encoders:
            tx_data["card4"] = safe_encode(encoders["card4"], card_network)
        if "card6" in encoders:
            tx_data["card6"] = safe_encode(encoders["card6"], card_type)
        if "P_email_category" in encoders:
            tx_data["P_email_category"] = safe_encode(encoders["P_email_category"], email_category)
        if "R_email_category" in encoders:
            tx_data["R_email_category"] = safe_encode(encoders["R_email_category"], email_category)
        if "dist1_bucket" in encoders:
            bucket = ("very_distant" if dist1 > 500 else
                      "distant" if dist1 > 200 else
                      "regional" if dist1 > 50 else
                      "local" if dist1 > 0 else "unknown")
            tx_data["dist1_bucket"] = safe_encode(encoders["dist1_bucket"], bucket)

        # Predict
        X_input = pd.DataFrame([tx_data])[feature_cols]
        proba   = float(model.predict(X_input)[0])

        # ── Display result ───────────────────────────────────────────────
        st.markdown("---")
        st.subheader("Risk Assessment")

        risk_col1, risk_col2, risk_col3 = st.columns([1, 1, 2])

        with risk_col1:
            st.metric("Fraud Probability", f"{proba*100:.1f}%")

        with risk_col2:
            if proba >= 0.5:
                st.metric("Risk Level", "🔴 HIGH", "Block & review")
            elif proba >= 0.3:
                st.metric("Risk Level", "🟡 MEDIUM", "Review")
            elif proba >= 0.1:
                st.metric("Risk Level", "🟢 LOW", "Monitor")
            else:
                st.metric("Risk Level", "✅ MINIMAL", "Approve")

        with risk_col3:
            if proba >= 0.5:
                st.error(
                    "**High fraud risk detected.** This transaction shows multiple "
                    "indicators consistent with fraudulent behaviour. Recommend "
                    "blocking and routing to fraud review queue."
                )
            elif proba >= 0.3:
                st.warning(
                    "**Moderate fraud risk.** Some signals warrant attention. "
                    "Recommend manual review before processing."
                )
            else:
                st.success(
                    "**Low fraud risk.** Transaction characteristics align with "
                    "normal customer behaviour patterns."
                )

        # ── Explain prediction with SHAP ─────────────────────────────────
        st.markdown("---")
        st.subheader("🧠 Why? — SHAP Explanation")

        explainer = shap.TreeExplainer(model)
        shap_vals_single = explainer.shap_values(X_input)

        explanation_df = pd.DataFrame({
            "Feature":    feature_cols,
            "Your Value": X_input.iloc[0].values,
            "SHAP Impact": shap_vals_single[0],
        }).sort_values("SHAP Impact", key=abs, ascending=False).head(8)

        explanation_df["Direction"] = explanation_df["SHAP Impact"].apply(
            lambda x: "🔴 Increases fraud risk" if x > 0 else "🟢 Decreases fraud risk"
        )
        explanation_df["SHAP Impact"] = explanation_df["SHAP Impact"].round(3)

        st.markdown("**Top 8 features driving this prediction:**")
        st.dataframe(
            explanation_df[["Feature", "Your Value", "SHAP Impact", "Direction"]],
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "🔴 Red factors pushed the fraud probability UP. "
            "🟢 Green factors pushed it DOWN. "
            "The magnitude tells you how much each one mattered."
        )

# ═══════════════════════════════════════════════════════════════════════════
# PAGE 3: GLOBAL SHAP
# ═══════════════════════════════════════════════════════════════════════════
elif page == "🧠 SHAP Explainability":

    st.title("🧠 Model Explainability — SHAP Analysis")
    st.markdown(
        "Understanding the model is just as important as building it. "
        "SHAP (SHapley Additive exPlanations) shows exactly how each feature "
        "contributes to fraud predictions."
    )
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Global Feature Impact")
        st.image(
            str(ARTIFACTS_DIR / "shap_summary.png"),
            caption=(
                "Each dot is one transaction. Red = high feature value, "
                "blue = low. Position shows impact on fraud probability."
            )
        )
        st.markdown(
            """
            **How to read this chart:**
            Features are ordered by importance. A wider spread = bigger impact
            on predictions. Colour shows whether high or low feature values
            push toward fraud.
            """
        )

    with col2:
        st.subheader("Mean Absolute SHAP Importance")
        st.image(
            str(ARTIFACTS_DIR / "shap_bar.png"),
            caption="The features the model relies on most, on average."
        )
        st.markdown(
            """
            **What this tells us:**
            These are the top fraud signals our model has learned. The order
            here often differs from raw feature importance because SHAP measures
            *actual contribution to predictions*, not just split frequency.
            """
        )

    st.markdown("---")

    st.subheader("Per-Transaction Explanation (SHAP Waterfall)")
    st.image(
        str(ARTIFACTS_DIR / "shap_waterfall_fraud.png"),
        caption="Example: how one specific transaction got its fraud score."
    )
    st.markdown(
        """
        **Why this matters for production:**
        When a model flags a transaction, the fraud team needs to know *why* —
        not just that it scored high. A waterfall chart like this lets an
        analyst see exactly which features tipped the model, in plain language.
        That's the difference between a black-box model and an actionable one.
        """
    )

# ═══════════════════════════════════════════════════════════════════════════
# PAGE 4: ABOUT
# ═══════════════════════════════════════════════════════════════════════════
elif page == "📖 About the Project":

    st.title("📖 About This Project")
    st.markdown("---")

    st.markdown(
        """
        ### The Business Problem

        Payment fraud costs the global financial industry over **$40 billion
        annually**. Most fraud models look great in a notebook and fail the
        moment they hit production — because the real problem isn't the model,
        it's the pipeline that feeds it.

        ### What This Project Builds

        An end-to-end fraud detection pipeline addressing the four common
        production failure modes:

        | Problem | Solution |
        |---|---|
        | Fragmented multi-source data | Medallion lakehouse (bronze → silver → gold) |
        | Dirty data feeding the model | Great Expectations data quality contracts |
        | Black-box predictions | SHAP-based per-transaction explanations |
        | No visibility into model behaviour | Interactive dashboard with risk scoring |

        ### Tech Stack

        - **Lakehouse**: Databricks + Delta Lake (Unity Catalog)
        - **Transformation**: PySpark + medallion architecture
        - **Data Quality**: Great Expectations
        - **Model**: LightGBM with `scale_pos_weight` for imbalance handling
        - **Explainability**: SHAP TreeExplainer
        - **Dashboard**: Streamlit + Streamlit Cloud

        ### Dataset

        IEEE-CIS Fraud Detection — 590,000 real transactions from Vesta
        Corporation with 3.5% fraud rate. Available on Kaggle.

        ### Pipeline Architecture
        """
    )

    st.code(
        """
        Raw CSVs (590k transactions, 144k identity records)
            ↓
        Bronze Delta Lake — versioned raw ingestion
            ↓
        Silver Delta Lake — joined, cleaned, type-cast
            ↓
        Great Expectations — data quality gate
            ↓
        Gold Delta Lake — engineered fraud features
            ↓
        LightGBM — temporal train/val split, imbalance handling
            ↓
        SHAP — global + local explainability
            ↓
        Streamlit Dashboard — live scoring + explanations
        """,
        language="text"
    )

    st.markdown("---")
    st.subheader("Key Performance Metrics")
    st.code(json.dumps(metrics, indent=2), language="json")
