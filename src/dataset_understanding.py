
import pandas as pd
from pathlib import Path

project_folder = Path(__file__).resolve().parent.parent
dataset_folder = project_folder / "datasets"

datasets = {
    "Telecom": "telecom_churn.csv",
    "E-commerce": "ecommerce_churn.csv",
    "Banking": "banking_churn.csv"
}

for industry, filename in datasets.items():

    file_path = dataset_folder / filename

    print("\n" + "=" * 60)
    print(industry, "CUSTOMER DATASET")
    print("=" * 60)

    if not file_path.exists():
        print("File not found:", file_path)
        continue

    df = pd.read_csv(file_path)

    print("\n1. FIRST FIVE RECORDS")
    print(df.head())

    print("\n2. DATASET DIMENSIONS")
    print("Rows and Columns:", df.shape)

    print("\n3. COLUMN NAMES")
    print(df.columns.tolist())

    print("\n4. DATA TYPES AND INFORMATION")
    df.info()

    print("\n5. MISSING VALUES")
    print(df.isnull().sum())

    print("\n6. DUPLICATE RECORDS")
    print(df.duplicated().sum())

    print("\n7. STATISTICAL SUMMARY")
    print(df.describe(include="all").T)

    print("\n8. POSSIBLE CHURN TARGET COLUMNS")
    target_candidates = [
        col for col in df.columns
        if col.strip().lower() in ["churn", "exited", "churned"]
    ]

    if target_candidates:
        for col in target_candidates:
            print("\nTarget column:", col)
            print(df[col].value_counts(dropna=False))
    else:
        print("No standard churn target column found.")
