
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project folder
project_folder = Path(__file__).resolve().parent.parent

# Load cleaned Banking dataset
file_path = project_folder / "datasets" / "banking_churn_cleaned.csv"
df = pd.read_csv(file_path)

print("BANKING EXPLORATORY DATA ANALYSIS")

# Dataset information
print("\nDataset shape:", df.shape)

print("\nChurn distribution:")
print(df["Exited"].value_counts())

print("\nChurn percentage:")
print(df["Exited"].value_counts(normalize=True) * 100)

sns.set_theme(style="whitegrid")

# 1. Churn distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="Exited")
plt.title("Banking Customer Exit Distribution")
plt.xlabel("Exited (0 = Stayed, 1 = Exited)")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(project_folder / "visualizations" / "banking_churn_distribution.png")
plt.show()

# 2. Age vs exit
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Exited", y="Age")
plt.title("Customer Age vs Exit")
plt.xlabel("Exited")
plt.ylabel("Age")
plt.tight_layout()
plt.savefig(project_folder / "visualizations" / "banking_age_exit.png")
plt.show()

# 3. Active membership vs exit
plt.figure(figsize=(8, 5))
sns.countplot(data=df, x="IsActiveMember", hue="Exited")
plt.title("Active Membership vs Customer Exit")
plt.xlabel("Active Member (0 = No, 1 = Yes)")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(project_folder / "visualizations" / "banking_active_member_exit.png")
plt.show()

# 4. Balance vs exit
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="Exited", y="Balance")
plt.title("Account Balance vs Customer Exit")
plt.xlabel("Exited")
plt.ylabel("Account Balance")
plt.tight_layout()
plt.savefig(project_folder / "visualizations" / "banking_balance_exit.png")
plt.show()

print("\nBanking EDA completed successfully!")
print("Charts saved in visualizations folder.")
