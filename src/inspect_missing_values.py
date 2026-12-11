
import pandas as pd
from pathlib import Path

project_folder = Path(__file__).resolve().parent.parent
file_path = project_folder / "datasets" / "telecom_churn.csv"

df = pd.read_csv(file_path)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

missing_rows = df[df["TotalCharges"].isnull()]

print("Number of missing rows:", len(missing_rows))

print("\nCustomers with missing TotalCharges:")
print(missing_rows[
    ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
])

print("\nTenure values of missing customers:")
print(missing_rows["tenure"].value_counts())
