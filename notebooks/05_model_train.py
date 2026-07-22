# ============================================================
# Fraud Detection — Model Training
# Run in  : VS Code (local)
# Input   : data/raw/train_transaction.csv
#           data/raw/train_identity.csv
# Output  : outputs/ folder with model + SHAP artifacts
# ============================================================


# %% [markdown]
# ## 0. Setup

# %%
import os
import json
import pickle
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import lightgbm as lgb
import shap

from sklearn.metrics import (
    roc_auc_score, average_precision_score,
    confusion_matrix, precision_recall_curve, roc_curve
)
from sklearn.preprocessing import LabelEncoder

print(f"LightGBM : {lgb.__version__}")
print(f"SHAP     : {shap.__version__}")
print(f"pandas   : {pd.__version__}")

# %%
# Output folder — all artifacts saved here
OUTPUT_DIR = "../outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Outputs → {OUTPUT_DIR}/")

# %% [markdown]
# ## 1. Load Raw CSVs

# %%
DATA_PATH = "C:/Users/DELL/Desktop/FinTech/Raw_DATA/"

print("Loading train_transaction.csv ...")
df_trans = pd.read_csv(DATA_PATH + "train_transaction.csv")
print(f"  Rows    : {len(df_trans):,}")
print(f"  Columns : {len(df_trans.columns)}")

# %%
print("Loading train_identity.csv ...")
df_id = pd.read_csv(DATA_PATH + "train_identity.csv")
print(f"  Rows    : {len(df_id):,}")
print(f"  Columns : {len(df_id.columns)}")

# %%
print(f"Fraud rate in raw data: {df_trans['isFraud'].mean()*100:.2f}%")
df_trans["isFraud"].value_counts()

# %% [markdown]
# ## 2. Join & Basic Features
# Mirrors what the silver layer did in Databricks.

# %%
print("Joining transaction + identity ...")
df = df_trans.merge(df_id, on="TransactionID", how="left")

# Identity flag BEFORE fillna
df["has_identity_flag"] = df["id_01"].notna().astype(int)

print(f"  Total rows      : {len(df):,}")
print(f"  Has identity    : {df['has_identity_flag'].sum():,} ({df['has_identity_flag'].mean()*100:.1f}%)")

# %%
# Nulls — same strategy as silver layer
num_cols = df.select_dtypes(include="number").columns.tolist()
cat_cols = df.select_dtypes(include="object").columns.tolist()

# V, D columns → -999 (sentinel: check not triggered / never seen)
v_cols = [c for c in df.columns if c.startswith("V")]
d_cols = [c for c in df.columns if c.startswith("D")]
c_cols = [c for c in df.columns if c.startswith("C")]
m_cols = [c for c in df.columns if c.startswith("M")]

df[v_cols] = df[v_cols].fillna(-999)
df[d_cols] = df[d_cols].fillna(-999)
df[c_cols] = df[c_cols].fillna(0)
df[m_cols] = df[m_cols].fillna("unknown")

# Card, address, distance
df["card1"] = df["card1"].fillna(0)
df["card2"] = df["card2"].fillna(0)
df["card3"] = df["card3"].fillna(0)
df["card5"] = df["card5"].fillna(0)
df["card4"] = df["card4"].fillna("unknown")
df["card6"] = df["card6"].fillna("unknown")
df["addr1"] = df["addr1"].fillna(0)
df["addr2"] = df["addr2"].fillna(0)
df["dist1"] = df["dist1"].fillna(-1)
df["dist2"] = df["dist2"].fillna(-1)

# Email
df["P_emaildomain"] = df["P_emaildomain"].fillna("unknown").str.lower().str.strip()
df["R_emaildomain"] = df["R_emaildomain"].fillna("unknown").str.lower().str.strip()

# Device
df["DeviceType"] = df["DeviceType"].fillna("unknown")
df["DeviceInfo"] = df["DeviceInfo"].fillna("unknown")

# id_ columns
id_num = [c for c in df.columns if c.startswith("id_") and df[c].dtype in ["float64","int64"]]
id_cat = [c for c in df.columns if c.startswith("id_") and c not in id_num]
df[id_num] = df[id_num].fillna(-999)
df[id_cat] = df[id_cat].fillna("unknown")

print("Null strategy applied.")
print(f"  Remaining nulls: {df.isnull().sum().sum()}")

# %% [markdown]
# ## 3. Time Features

# %%
df["tx_hour"]        = (df["TransactionDT"] // 3600 % 24).astype(int)
df["tx_day_of_week"] = (df["TransactionDT"] // 86400 % 7).astype(int)
df["is_night_tx"]    = df["tx_hour"].between(0, 5).astype(int)

print("Time features: tx_hour, tx_day_of_week, is_night_tx")
print(f"  Night fraud rate : {df[df['is_night_tx']==1]['isFraud'].mean()*100:.2f}%")
print(f"  Day fraud rate   : {df[df['is_night_tx']==0]['isFraud'].mean()*100:.2f}%")

# %% [markdown]
# ## 4. Email Bucketing

# %%
MAJOR = [
    "gmail.com","yahoo.com","hotmail.com","outlook.com",
    "icloud.com","live.com","aol.com","me.com",
    "msn.com","comcast.net","protonmail.com","yahoo.fr",
    "hotmail.fr","live.fr","anonymous.com"
]

def email_bucket(val):
    if val == "unknown": return "unknown"
    return "major" if val in MAJOR else "minor"

df["P_email_category"] = df["P_emaildomain"].apply(email_bucket)
df["R_email_category"] = df["R_emaildomain"].apply(email_bucket)

print("Email buckets:")
print(df["P_email_category"].value_counts().to_string())

# %% [markdown]
# ## 5. Card Velocity Features

# %%
print("Computing card velocity features ...")

card_stats = (
    df.groupby("card1")["TransactionAmt"]
    .agg(
        card_avg_amt="mean",
        card_std_amt="std",
        card_max_amt="max",
        card_min_amt="min",
        card_tx_count="count"
    )
    .reset_index()
)

df = df.merge(card_stats, on="card1", how="left")
df["card_std_amt"]  = df["card_std_amt"].fillna(0)
df["card_amt_range"]= df["card_max_amt"] - df["card_min_amt"]

print(f"  card_avg_amt   : {df['card_avg_amt'].mean():.2f} avg across cards")
print(f"  card_tx_count  : {df['card_tx_count'].mean():.1f} avg tx per card")

# %% [markdown]
# ## 6. Behavioural Deviation Features

# %%
df["amt_vs_avg_ratio"] = (df["TransactionAmt"] / (df["card_avg_amt"] + 0.01)).astype(float)
df["is_card_max_tx"]   = (df["TransactionAmt"] >= df["card_max_amt"]).astype(int)
df["is_high_value"]    = (df["TransactionAmt"] > 1000).astype(int)
df["is_micro_tx"]      = (df["TransactionAmt"] < 10).astype(int)

print("Behavioural features created:")
print(f"  Micro tx fraud rate  : {df[df['is_micro_tx']==1]['isFraud'].mean()*100:.2f}%")
print(f"  High value fraud rate: {df[df['is_high_value']==1]['isFraud'].mean()*100:.2f}%")
print(f"  Avg amt_vs_avg (fraud)    : {df[df['isFraud']==1]['amt_vs_avg_ratio'].mean():.2f}x")
print(f"  Avg amt_vs_avg (legit)    : {df[df['isFraud']==0]['amt_vs_avg_ratio'].mean():.2f}x")

# %% [markdown]
# ## 7. Distance Features

# %%
df["dist1_clean"]      = df["dist1"].clip(lower=0)
df["is_high_distance"] = (df["dist1_clean"] > 300).astype(int)
df["dist1_bucket"]     = pd.cut(
    df["dist1_clean"],
    bins=[-1, 0, 50, 200, 500, float("inf")],
    labels=["unknown","local","regional","distant","very_distant"]
).astype(str)

print("Distance features created.")

# %% [markdown]
# ## 8. M Feature Aggregation

# %%
df["m_match_count"] = df[m_cols].apply(lambda r: (r == "T").sum(), axis=1)
df["m_fail_count"]  = df[m_cols].apply(lambda r: (r == "F").sum(), axis=1)
df["m_fail_ratio"]  = (
    df["m_fail_count"] /
    (df["m_match_count"] + df["m_fail_count"] + 0.01)
)

print("M feature aggregations:")
print(f"  Avg fail ratio (fraud) : {df[df['isFraud']==1]['m_fail_ratio'].mean():.3f}")
print(f"  Avg fail ratio (legit) : {df[df['isFraud']==0]['m_fail_ratio'].mean():.3f}")

# %% [markdown]
# ## 9. D Feature Signals

# %%
df["d1_days_on_network"]     = df["D1"].clip(lower=-1).fillna(-1)
df["is_new_card"]            = df["d1_days_on_network"].between(0, 30).astype(int)
df["d15_days_since_last_tx"] = df["D15"].clip(lower=-1).fillna(-1)

print("D features created:")
print(f"  New card fraud rate: {df[df['is_new_card']==1]['isFraud'].mean()*100:.2f}%")

# %% [markdown]
# ## 10. Select Final Feature Set

# %%
TOP_C = ["C1","C2","C6","C11","C13","C14"]
TOP_C = [c for c in TOP_C if c in df.columns]

FEATURE_COLS = [
    # Transaction
    "TransactionAmt", "ProductCD",
    "card1", "card2", "card4", "card6",
    "addr1", "addr2",

    # Time
    "tx_hour", "tx_day_of_week", "is_night_tx",

    # Identity
    "has_identity_flag", "P_email_category", "R_email_category",

    # Card velocity
    "card_tx_count", "card_avg_amt", "card_std_amt",
    "card_max_amt",  "card_min_amt",  "card_amt_range",

    # Behavioural
    "amt_vs_avg_ratio", "is_card_max_tx",
    "is_high_value",    "is_micro_tx",

    # Distance
    "dist1_clean", "dist1_bucket", "is_high_distance",

    # M aggregations
    "m_match_count", "m_fail_count", "m_fail_ratio",

    # D signals
    "d1_days_on_network", "is_new_card", "d15_days_since_last_tx",

] + TOP_C

# Keep only columns that exist
FEATURE_COLS = [c for c in FEATURE_COLS if c in df.columns]
print(f"Final feature count: {len(FEATURE_COLS)}")

# %% [markdown]
# ## 11. Label Encode Categoricals

# %%
CAT_COLS = ["ProductCD","card4","card6",
            "P_email_category","R_email_category","dist1_bucket"]
CAT_COLS = [c for c in CAT_COLS if c in FEATURE_COLS]

le_dict = {}
for col in CAT_COLS:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col].astype(str))
    le_dict[col] = le
    print(f"  {col}: {len(le.classes_)} classes")

# %% [markdown]
# ## 12. Temporal Train / Val Split
# Never random shuffle — train on past, validate on future.

# %%
df = df.sort_values("TransactionDT").reset_index(drop=True)

SPLIT     = 0.80
split_idx = int(len(df) * SPLIT)

df_train  = df.iloc[:split_idx]
df_val    = df.iloc[split_idx:]

X_train = df_train[FEATURE_COLS]
y_train = df_train["isFraud"]
X_val   = df_val[FEATURE_COLS]
y_val   = df_val["isFraud"]

fraud_count  = y_train.sum()
legit_count  = len(y_train) - fraud_count
scale_pos_wt = legit_count / fraud_count

print(f"Train : {len(X_train):,} rows  ({y_train.mean()*100:.2f}% fraud)")
print(f"Val   : {len(X_val):,}   rows  ({y_val.mean()*100:.2f}% fraud)")
print(f"scale_pos_weight : {scale_pos_wt:.1f}x")

# %% [markdown]
# ## 13. Train LightGBM

# %%
PARAMS = {
    "objective":        "binary",
    "metric":           ["auc","average_precision"],
    "boosting_type":    "gbdt",
    "num_leaves":       63,
    "learning_rate":    0.05,
    "scale_pos_weight": scale_pos_wt,
    "min_child_samples":20,
    "subsample":        0.8,
    "colsample_bytree": 0.8,
    "reg_alpha":        0.1,
    "reg_lambda":       0.1,
    "random_state":     42,
    "verbose":          -1,
}

dtrain = lgb.Dataset(X_train, label=y_train,
                     categorical_feature=CAT_COLS, free_raw_data=False)
dval   = lgb.Dataset(X_val, label=y_val,
                     categorical_feature=CAT_COLS, free_raw_data=False,
                     reference=dtrain)

print("Training LightGBM — logs every 100 rounds ...")
model = lgb.train(
    params          = PARAMS,
    train_set       = dtrain,
    num_boost_round = 500,
    valid_sets      = [dtrain, dval],
    valid_names     = ["train","val"],
    callbacks       = [lgb.early_stopping(50), lgb.log_evaluation(100)],
)
print(f"\nBest iteration: {model.best_iteration}")

# %% [markdown]
# ## 14. Evaluate

# %%
y_pred = model.predict(X_val, num_iteration=model.best_iteration)

auc_roc = roc_auc_score(y_val, y_pred)
auc_pr  = average_precision_score(y_val, y_pred)

def threshold_metrics(y_true, y_prob, t):
    y_p = (y_prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_p).ravel()
    p  = tp / (tp+fp+1e-9)
    r  = tp / (tp+fn+1e-9)
    f1 = 2*p*r / (p+r+1e-9)
    return dict(precision=round(p,4), recall=round(r,4),
                f1=round(f1,4), tp=int(tp), fp=int(fp), fn=int(fn))

m05 = threshold_metrics(y_val, y_pred, 0.5)
m03 = threshold_metrics(y_val, y_pred, 0.3)

print("=" * 55)
print("MODEL METRICS")
print("=" * 55)
print(f"  AUC-ROC : {auc_roc:.4f}")
print(f"  AUC-PR  : {auc_pr:.4f}")
print()
print(f"  Threshold 0.5:")
print(f"    Precision : {m05['precision']}  ({m05['tp']} correct flags)")
print(f"    Recall    : {m05['recall']}  ({m05['fn']} fraud missed)")
print(f"    F1        : {m05['f1']}")
print()
print(f"  Threshold 0.3 (recommended):")
print(f"    Precision : {m03['precision']}  ({m03['tp']} correct flags)")
print(f"    Recall    : {m03['recall']}  ({m03['fn']} fraud missed)")
print(f"    F1        : {m03['f1']}")

metrics = {
    "auc_roc": round(auc_roc,4), "auc_pr": round(auc_pr,4),
    "threshold_05": m05, "threshold_03": m03,
    "best_iteration": model.best_iteration,
    "n_features": len(FEATURE_COLS),
    "scale_pos_weight": round(scale_pos_wt,2),
}
with open(f"{OUTPUT_DIR}/metrics.json","w") as f:
    json.dump(metrics, f, indent=2)
print(f"\nSaved → {OUTPUT_DIR}/metrics.json")

# %% [markdown]
# ## 15. ROC + PR Curves

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 5),
                         facecolor="white")

fpr, tpr, _ = roc_curve(y_val, y_pred)
axes[0].plot(fpr, tpr, color="#E63946", lw=2,
             label=f"AUC-ROC = {auc_roc:.4f}")
axes[0].plot([0,1],[0,1],"k--",lw=1)
axes[0].set_title("ROC Curve", fontweight="bold")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].spines[["top","right"]].set_visible(False)
axes[0].legend()

prec_c, rec_c, _ = precision_recall_curve(y_val, y_pred)
axes[1].plot(rec_c, prec_c, color="#457B9D", lw=2,
             label=f"AUC-PR = {auc_pr:.4f}")
axes[1].axhline(y=y_val.mean(), color="grey", linestyle="--",
                label=f"Baseline ({y_val.mean():.3f})")
axes[1].set_title("Precision-Recall Curve", fontweight="bold")
axes[1].set_xlabel("Recall")
axes[1].set_ylabel("Precision")
axes[1].spines[["top","right"]].set_visible(False)
axes[1].legend()

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/roc_pr_curves.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved → {OUTPUT_DIR}/roc_pr_curves.png")

# %% [markdown]
# ## 16. Feature Importance

# %%
importance = pd.DataFrame({
    "feature":    model.feature_name(),
    "importance": model.feature_importance(importance_type="gain")
}).sort_values("importance", ascending=False)

fig, ax = plt.subplots(figsize=(10,7), facecolor="white")
top20 = importance.head(20)
ax.barh(top20["feature"][::-1], top20["importance"][::-1],
        color="#2A9D8F", alpha=0.85, edgecolor="white")
ax.set_title("Top 20 Features by Gain", fontweight="bold")
ax.set_xlabel("Feature Importance (Gain)")
ax.spines[["top","right"]].set_visible(False)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()

importance.to_csv(f"{OUTPUT_DIR}/feature_importance.csv", index=False)
print("Top 10 features:")
print(importance.head(10).to_string(index=False))

# %% [markdown]
# ## 17. SHAP Values
# Takes ~3-5 minutes on 5,000 samples.

# %%
print("Computing SHAP values ...")
SHAP_N      = min(1000, len(X_val))
X_shap      = X_val.sample(n=SHAP_N, random_state=42).reset_index(drop=True)
explainer   = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_shap)
print(f"Done. Shape: {shap_values.shape}")

# %%
# Global summary plot
plt.figure(figsize=(10,8), facecolor="white")
shap.summary_plot(shap_values, X_shap,
                  feature_names=FEATURE_COLS,
                  max_display=20, show=False)
plt.title("SHAP Summary — Global Feature Impact",
          fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/shap_summary.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved → {OUTPUT_DIR}/shap_summary.png")

# %%
# SHAP bar plot
plt.figure(figsize=(10,7), facecolor="white")
shap.summary_plot(shap_values, X_shap,
                  feature_names=FEATURE_COLS,
                  plot_type="bar", max_display=20, show=False)
plt.title("Mean |SHAP| — Feature Importance",
          fontweight="bold", pad=15)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/shap_bar.png", dpi=150, bbox_inches="tight")
plt.show()

# %%
# Waterfall for highest-confidence fraud transaction
y_val_arr  = y_val.reset_index(drop=True).values
fraud_mask = (y_val_arr == 1)
pred_arr   = model.predict(X_val, num_iteration=model.best_iteration)

fraud_scores = [(i, pred_arr[i]) for i in range(len(pred_arr)) if fraud_mask[i]]
best_i       = max(fraud_scores, key=lambda x: x[1])[0]
score        = pred_arr[best_i]

print(f"Highest-confidence fraud:")
print(f"  Score : {score:.4f}")

shap_idx = min(best_i, len(shap_values)-1)
tx_df = pd.DataFrame({
    "feature": FEATURE_COLS,
    "shap":    shap_values[shap_idx],
    "value":   X_shap.iloc[shap_idx].values
}).sort_values("shap", ascending=False)

print("\nTop fraud signals (SHAP pushing score UP):")
print(tx_df[tx_df["shap"] > 0].head(7).to_string(index=False))

plt.figure(figsize=(10,6), facecolor="white")
shap.waterfall_plot(
    shap.Explanation(
        values        = shap_values[shap_idx],
        base_values   = explainer.expected_value,
        data          = X_shap.iloc[shap_idx].values,
        feature_names = FEATURE_COLS
    ),
    max_display=12, show=False
)
plt.title(f"Why this transaction scored {score:.2f} — FRAUD",
          fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/shap_waterfall_fraud.png",
            dpi=150, bbox_inches="tight")
plt.show()
print(f"Saved → {OUTPUT_DIR}/shap_waterfall_fraud.png")

# %% [markdown]
# ## 18. Save All Artifacts

# %%
# Model
model.save_model(f"{OUTPUT_DIR}/fraud_lgbm_model.txt")
print(f"Model     → {OUTPUT_DIR}/fraud_lgbm_model.txt")

# Label encoders
with open(f"{OUTPUT_DIR}/label_encoders.pkl","wb") as f:
    pickle.dump(le_dict, f)
print(f"Encoders  → {OUTPUT_DIR}/label_encoders.pkl")

# Feature list
with open(f"{OUTPUT_DIR}/feature_cols.json","w") as f:
    json.dump(FEATURE_COLS, f)
print(f"Features  → {OUTPUT_DIR}/feature_cols.json")

# SHAP data for dashboard
shap_df = pd.DataFrame(shap_values, columns=FEATURE_COLS)
shap_df.to_parquet(f"{OUTPUT_DIR}/shap_values_sample.parquet", index=False)
X_shap.to_parquet(f"{OUTPUT_DIR}/X_shap_sample.parquet", index=False)
print(f"SHAP data → {OUTPUT_DIR}/shap_values_sample.parquet")

# Expected value (base rate for waterfall in dashboard)
with open(f"{OUTPUT_DIR}/shap_expected_value.json","w") as f:
    json.dump({"expected_value": float(explainer.expected_value)}, f)
print(f"Base val  → {OUTPUT_DIR}/shap_expected_value.json")

# %%
print()
print("=" * 55)
print("TRAINING COMPLETE")
print("=" * 55)
print(f"  AUC-ROC : {auc_roc:.4f}")
print(f"  AUC-PR  : {auc_pr:.4f}")
print(f"  Recall (t=0.3) : {m03['recall']}")
print()
print("  Artifacts saved:")
print(f"    fraud_lgbm_model.txt")
print(f"    label_encoders.pkl")
print(f"    feature_cols.json")
print(f"    metrics.json")
print(f"    shap_values_sample.parquet")
print(f"    X_shap_sample.parquet")
print(f"    shap_expected_value.json")
print(f"    roc_pr_curves.png")
print(f"    feature_importance.png")
print(f"    shap_summary.png")
print(f"    shap_waterfall_fraud.png")
print()
print("  NEXT → Build Streamlit dashboard")
