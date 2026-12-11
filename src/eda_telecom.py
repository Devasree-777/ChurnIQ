
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project folder
project_folder = Path(__file__).resolve().parent.parent

# Load cleaned Telecom dataset
file_path = project_folder / "datasets" / "telecom_churn_cleaned.csv"
df = pd.read_csv(file_path)

# Convert TotalCharges into numeric format
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

print("TELECOM EXPLORATORY DATA ANALYSIS")

# Dataset information
print("\nDataset shape:", df.shape)

print("\nChurn distribution:")
print(df["Churn"].value_counts())

print("\nChurn percentage:")
print(df["Churn"].value_counts(normalize=True) * 100)

# Set chart style
sns.set_theme(style="whitegrid")

# 1. Churn distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Churn")
plt.title("Telecom Customer Churn Distribution")
plt.xlabel("Customer Churn")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(project_folder / "visualizations" / "telecom_churn_distribution.png")
plt.show()

# 2. Contract type vs churn
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="Contract", hue="Churn")
plt.title("Contract Type vs Customer Churn")
plt.xlabel("Contract Type")
plt.ylabel("Number of Customers")
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig(project_folder / "visualizations" / "telecom_contract_churn.png")
plt.show()

# 3. Monthly charges vs churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="MonthlyCharges")
plt.title("Monthly Charges vs Customer Churn")
plt.xlabel("Customer Churn")
plt.ylabel("Monthly Charges")
plt.tight_layout()
plt.savefig(project_folder / "visualizations" / "telecom_monthly_charges.png")
plt.show()

# 4. Tenure vs churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Churn", y="tenure")
plt.title("Customer Tenure vs Churn")
plt.xlabel("Customer Churn")
plt.ylabel("Tenure (Months)")
plt.tight_layout()
plt.savefig(project_folder / "visualizations" / "telecom_tenure_churn.png")
plt.show()

print("\nTelecom EDA completed successfully!")
print("Charts saved in visualizations folder.")
