# Fintech Fraud Intelligence Pipeline

> **The problem:** Most fraud detection models look great in a notebook and fail the moment they hit production. This project shows exactly why — and builds a pipeline that doesn't.

---

## The Business Problem

Payment fraud costs the global financial industry $40B+ annually. But the real problem isn't the fraud itself — it's that most fraud systems are built backwards:

- Raw data from multiple systems (payment processor + identity layer) with no shared schema
- Models trained on clean, balanced data that never looks like production data
- Black-box predictions that fraud analysts can't act on
- No monitoring for when the model silently degrades

This pipeline addresses all four.

---

## What This Project Builds

An end-to-end fraud intelligence pipeline on real Vesta Corporation transaction data (590k transactions, 3.5% fraud rate):

```
Raw multi-source data
    → Bronze Delta Lake (raw, versioned)
    → Silver Delta Lake (cleaned, joined, quality-checked)
    → Gold Delta Lake (fraud-signal features)
    → LightGBM model (tracked in MLflow)
    → SHAP explainability layer
    → Streamlit dashboard (live risk scoring)
```

---

## Key Findings from EDA

1. A naive "predict everything as legitimate" model scores 96.5% accuracy — and catches zero fraud
2. Fraud peaks at two amount extremes: <$10 (card testing) and >$1,000 (maximising take)
3. Fraud spikes between midnight–4am when transaction volumes are lowest
4. ProductCD type C has 3× the average fraud rate
5. Transactions with NO identity data have a higher fraud rate — missing data is a signal, not a gap

---

## Tech Stack

| Layer | Technology |
|---|---|
| Data lakehouse | Databricks + Delta Lake |
| Transformation | PySpark + dbt |
| Data quality | Great Expectations |
| ML training | LightGBM + MLflow |
| Explainability | SHAP |
| Dashboard | Streamlit |
| Local dev | Python + pandas + VS Code |

---

## Project Structure

```
fintech-fraud-intelligence/
├── notebooks/
│   ├── 01_eda_fraud_patterns.ipynb     ← VS Code (pandas)
│   ├── 02_silver_layer.py              ← Databricks
│   ├── 03_data_quality.py              ← Databricks
│   ├── 04_gold_features.py             ← Databricks
│   ├── 05_model_train.py               ← Databricks + MLflow
│   └── 06_shap_explainability.py       ← Databricks
├── dashboard/
│   └── app.py                          ← Streamlit
├── src/
│   ├── features.py
│   └── quality.py
├── requirements.txt
└── .gitignore
```

---

## Getting Started

```bash
git clone https://github.com/yourusername/fintech-fraud-intelligence
cd fintech-fraud-intelligence
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Download IEEE-CIS dataset from:
# https://www.kaggle.com/c/ieee-fraud-detection
# Place CSVs in data/raw/

# Run EDA notebook in VS Code
jupyter notebook notebooks/01_eda_fraud_patterns.ipynb
```

---

## Medium Article

*"Why Most Fraud Models Fail in Production — And How to Build One That Doesn't"*  
→ [Link to article](#)

---

## Live Dashboard

→ [Streamlit App](#)
