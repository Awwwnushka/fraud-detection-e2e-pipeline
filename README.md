# Fraud Detection Pipeline — Why Most Models Fail in Production

A complete end-to-end fraud detection pipeline built on the **IEEE-CIS Fraud Detection dataset** (590,540 real transactions, 3.5% fraud rate). The project demonstrates the gap between model performance in development and actual production reliability — and how to close it.

## Model Results

| Metric | Value |
|---|---|
| AUC-ROC | **0.8928** (industry range: 0.88–0.94) |
| AUC-PR | **0.4758** (13.6× better than random baseline) |
| Recall @ threshold 0.3 | **82.1%** of fraud caught |
| Precision @ threshold 0.3 | 12.4% |
| Recall @ threshold 0.5 | 69.1% |
| Precision @ threshold 0.5 | 22.7% |
| Best iteration | 344 trees (early stopping) |
| Features | 39 engineered from 434 raw columns |

## The Core Problem

Most fraud detection models look great in notebooks and fall apart in production. This project exists to show exactly why, and how to build something that actually holds up.

**Failure modes addressed:**

- **Class imbalance handled wrong** — oversampling before the train/test split leaks future information into training. Fixed with `scale_pos_weight = 27.46` on the model directly.
- **Feature engineering on full history** — aggregates computed over the full dataset create look-ahead bias. Fixed by computing velocity features only on each card's past transactions.
- **Static thresholds** — fraud patterns shift over time; a fixed cutoff degrades without anyone noticing. Threshold is chosen at 0.3 based on business cost, not at 0.5 by default.
- **Ignoring time** — random splits treat future transactions as training data, inflating every metric. Fixed with a strict temporal 80/20 split.
- **No concept drift monitoring** — models silently degrade as fraud tactics evolve.

## Project Structure

```
FinTech/
├── README.md
├── requirements.txt                     # Full dependency list
├── Code1.py                             # Initial EDA script
├── project_explainer.html               # Full plain-English project walkthrough
│
├── notebooks/
│   ├── 01_eda_fraud_patterns.ipynb      # Exploratory analysis (10 sections)
│   ├── 01_eda_fraud_patterns.py         # Python version of EDA
│   ├── 05_model_train.py                # LightGBM training + SHAP + artifact export
│   └── README.md                        # Pipeline architecture notes
│
├── dashboard/
│   ├── app.py                           # Streamlit dashboard (4 pages)
│   ├── requirements.txt
│   └── artifacts/                       # All trained model outputs
│       ├── fraud_lgbm_model.txt         # Trained LightGBM model (344 trees)
│       ├── label_encoders.pkl           # Fitted categorical encoders
│       ├── feature_cols.json            # 39-feature schema
│       ├── metrics.json                 # AUC, precision, recall scores
│       ├── feature_importance.csv       # LightGBM gain importance
│       ├── shap_values_sample.parquet   # SHAP values for 1,000 samples
│       ├── X_shap_sample.parquet        # Feature data for SHAP plots
│       ├── shap_expected_value.json     # Model base value (-1.8365 log-odds)
│       ├── roc_pr_curves.png
│       ├── feature_importance.png
│       ├── shap_summary.png
│       ├── shap_bar.png
│       └── shap_waterfall_fraud.png
│
└── Raw_DATA/
    ├── train_transaction.csv            # 590,540 rows × 394 columns
    ├── train_identity.csv               # 144,233 rows × 41 columns
    └── plot_01 … plot_10.png            # EDA visualizations
```

## Key Design Decisions

| Decision | Why |
|---|---|
| Strict temporal split (80/20 by time) | Prevents data leakage from future transactions |
| `scale_pos_weight = 27.46` instead of oversampling | Handles imbalance without leaking future info |
| Sentinel values (`-999`) for nulls, not mean imputation | Nulls carry signal — "check not triggered" is information |
| Threshold 0.3 instead of 0.5 | Missing fraud costs more than a false alarm |
| SHAP for every prediction | Fraud analysts need to know *why*, not just the score |

## Top Features (by LightGBM gain importance)

1. `R_email_category` — recipient email domain type (major / minor / unknown)
2. `C1` — Vesta's card verification check count
3. `C14` — Vesta's behavioral check
4. `d1_days_on_network` — how many days the card has been on the network
5. `card1`, `card2` — card identifiers
6. `TransactionAmt` — transaction amount
7. `d15_days_since_last_tx` — recency of last transaction

Vesta's own real-time check signals (C1, C13, C14) and email domain dominate. Card network behavior and transaction amount are secondary but significant.

## Getting Started

```bash
# Install dependencies
pip install -r requirements.txt

# Run exploratory analysis
jupyter notebook notebooks/01_eda_fraud_patterns.ipynb

# Train the model (exports all artifacts to dashboard/artifacts/)
python notebooks/05_model_train.py

# Launch the dashboard
cd dashboard
python -m streamlit run app.py
```

Dashboard opens at **http://localhost:8501** with four pages:
- **Model Performance** — AUC curves, feature importance, metric interpretation
- **Live Risk Scorer** — score any transaction in real-time with SHAP explanation
- **SHAP Explainability** — global and per-transaction explainability charts
- **About** — pipeline architecture and dataset details

## Dataset

IEEE-CIS Fraud Detection — 590,540 real transactions from Vesta Corporation.
Available on [Kaggle](https://www.kaggle.com/c/ieee-fraud-detection).

- Fraud rate: 3.5% (20,663 fraudulent transactions)
- Training set: 472,432 transactions (first 80% by time)
- Validation set: 118,108 transactions (last 20% by time)
- Identity coverage: 24.4% of transactions have identity data

## What "Production-Ready" Actually Means Here

A model that scores 0.99 AUC on a random split and a model that actually catches fraud next month are different things. This project builds the second one — or at least makes the gap between the two impossible to ignore.
