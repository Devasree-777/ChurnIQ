
import pandas as pd
from pathlib import Path

project_folder = Path(__file__).resolve().parent.parent
dataset_folder = project_folder / "datasets"

files = {
    "Telecom": "telecom_churn_cleaned.csv",
    "E-commerce": "ecommerce_churn_cleaned.csv",
    "Banking": "banking_churn_cleaned.csv"
}

for industry, filename in files.items():

    file_path = dataset_folder / filename
    df = pd.read_csv(file_path)

    print("\n" + "=" * 40)
    print(industry, "CLEANED DATASET")
    print("=" * 40)

    print("Shape:", df.shape)
    print("Missing values:", df.isnull().sum().sum())
    print("Duplicates:", df.duplicated().sum())
    print("Columns:", list(df.columns))
