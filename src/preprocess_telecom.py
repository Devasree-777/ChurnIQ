
import pandas as pd
from pathlib import Path

# Project folder location
project_folder = Path(__file__).resolve().parent.parent

# Dataset location
file_path = project_folder / "datasets" / "telecom_churn.csv"

# Load dataset
df = pd.read_csv(file_path)

print("Before preprocessing:")
print("Missing TotalCharges:", df["TotalCharges"].isnull().sum())

# Convert TotalCharges into numeric format
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Fill missing TotalCharges for zero-tenure customers
df.loc[
    (df["tenure"] == 0) & (df["TotalCharges"].isnull()),
    "TotalCharges"
] = 0

print("\nAfter preprocessing:")
print("Missing TotalCharges:", df["TotalCharges"].isnull().sum())

print("\nZero-tenure customers:")
print(df[df["tenure"] == 0][
    ["tenure", "MonthlyCharges", "TotalCharges"]
].head(15))

# Save cleaned dataset
output_path = project_folder / "datasets" / "telecom_churn_cleaned.csv"

df.to_csv(output_path, index=False)

print("\nCleaned dataset saved successfully!")
print("File:", output_path)
print("Dataset shape:", df.shape)
