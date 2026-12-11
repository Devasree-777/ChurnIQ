
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project folder
project_folder = Path(__file__).resolve().parent.parent

# Load cleaned E-commerce dataset
file_path = project_folder / "datasets" / "ecommerce_churn_cleaned.csv"
df = pd.read_csv(file_path)

print("E-COMMERCE EXPLORATORY DATA ANALYSIS")

# Dataset information
print("\nDataset shape:", df.shape)

print("\nChurn distribution:")
print(df["ChurnStatus"].value_counts())

print("\nChurn percentage:")
print(df["ChurnStatus"].value_counts(normalize=True) * 100)

# Set chart style
sns.set_theme(style="whitegrid")

# 1. Churn distribution
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="ChurnStatus")
plt.title("E-commerce Customer Churn Distribution")
plt.xlabel("Churn Status (0 = Stayed, 1 = Churned)")
plt.ylabel("Number of Customers")
plt.tight_layout()
plt.savefig(project_folder / "visualizations" / "ecommerce_churn_distribution.png")
plt.show()

# 2. Satisfaction score vs churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="ChurnStatus", y="SatisfactionScore")
plt.title("Customer Satisfaction vs Churn")
plt.xlabel("Churn Status")
plt.ylabel("Satisfaction Score")
plt.tight_layout()
plt.savefig(project_folder / "visualizations" / "ecommerce_satisfaction_churn.png")
plt.show()

# 3. Order count vs churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="ChurnStatus", y="OrderCount")
plt.title("Number of Orders vs Customer Churn")
plt.xlabel("Churn Status")
plt.ylabel("Number of Orders")
plt.tight_layout()
plt.savefig(project_folder / "visualizations" / "ecommerce_orders_churn.png")
plt.show()

# 4. Days since last order vs churn
plt.figure(figsize=(8, 5))
sns.boxplot(data=df, x="ChurnStatus", y="DaysSinceLastOrder")
plt.title("Days Since Last Order vs Churn")
plt.xlabel("Churn Status")
plt.ylabel("Days Since Last Order")
plt.tight_layout()
plt.savefig(project_folder / "visualizations" / "ecommerce_last_order_churn.png")
plt.show()

print("\nE-commerce EDA completed successfully!")
print("Charts saved in visualizations folder.")
