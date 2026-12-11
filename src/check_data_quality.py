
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

    print("\n" + "=" * 50)
    print(industry, "DATA QUALITY CHECK")
    print("=" * 50)

    file_path = dataset_folder / filename

    df = pd.read_csv(file_path)

    # Remove extra spaces from text values
    for column in df.select_dtypes(include=["object", "str"]).columns:
        df[column] = df[column].str.strip()

    # Convert empty strings into missing values
    df = df.replace(r"^\s*$", pd.NA, regex=True)

    print("\nDataset shape:", df.shape)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nTotal missing values:", df.isnull().sum().sum())

    print("\nDuplicate records:", df.duplicated().sum())

    target_columns = [
        "Churn",
        "ChurnStatus",
        "Exited"
    ]

    for column in target_columns:
        if column in df.columns:
            print("\nTarget distribution:")
            print(df[column].value_counts(dropna=False))
