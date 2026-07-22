import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load locally — Kaggle files are just CSVs
df_trans = pd.read_csv("C:/Users/DELL/Desktop/FinTech/DATA/train_transaction.csv")
df_id = pd.read_csv("C:/Users/DELL/Desktop/FinTech/DATA/train_identity.csv")

# Shape and basic info
print("Transaction Shape:", df_trans.shape)
print("Identity Shape:", df_id.shape)

print("\nFirst 5 rows:")
print(df_trans.head())

# Fraud ratio
plt.figure(figsize=(6, 4))
df_trans["isFraud"].value_counts(normalize=True).plot(kind="bar")
plt.title("Fraud vs Legitimate - Class Imbalance")
plt.ylabel("Percentage")
plt.show()

# Transaction amount statistics
print("\nTransaction Amount Summary:")
print(df_trans["TransactionAmt"].describe())

# Null audit
null_pct = (
    df_trans.isnull().sum()
    .div(len(df_trans))
    .mul(100)
    .sort_values(ascending=False)
)

print("\nTop 30 Columns with Missing Values:")
print(null_pct.head(30))

# Join transaction and identity tables
merged = df_trans.merge(
    df_id,
    on="TransactionID",
    how="left"
)

has_identity = merged["id_01"].notna().sum()

print(
    f"\nTransactions WITH identity data: "
    f"{has_identity:,} "
    f"({has_identity / len(merged) * 100:.1f}%)"
)