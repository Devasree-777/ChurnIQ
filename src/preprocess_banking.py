
import pandas as pd
from pathlib import Path

project_folder = Path(__file__).resolve().parent.parent

file_path = project_folder / "datasets" / "banking_churn.csv"

df = pd.read_csv(file_path)

print("Before preprocessing:")
print("Dataset shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Duplicates:", df.duplicated().sum())

# Remove unnecessary identification columns
df = df.drop(columns=["RowNumber", "CustomerId", "Surname"])

print("\nAfter preprocessing:")
print("Dataset shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Duplicates:", df.duplicated().sum())

# Save cleaned dataset
output_path = project_folder / "datasets" / "banking_churn_cleaned.csv"

df.to_csv(output_path, index=False)

print("\nCleaned Banking dataset saved successfully!")
print("File:", output_path)
