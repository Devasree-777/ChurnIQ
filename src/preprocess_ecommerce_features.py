
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import joblib

project_folder = Path(__file__).resolve().parent.parent

file_path = project_folder / "datasets" / "ecommerce_churn_cleaned.csv"

df = pd.read_csv(file_path)

# Separate target and input features
X = df.drop(columns=["ChurnStatus"])
y = df["ChurnStatus"]

# Identify categorical and numerical columns
categorical_columns = X.select_dtypes(include=["object", "str"]).columns.tolist()
numerical_columns = X.select_dtypes(include=["number"]).columns.tolist()

print("Categorical columns:", categorical_columns)
print("Numerical columns:", numerical_columns)

# Numerical preprocessing
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing pipelines
preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# Transform input features
X_processed = preprocessor.fit_transform(X)

# Save preprocessing pipeline
model_folder = project_folder / "models"
model_folder.mkdir(exist_ok=True)

joblib.dump(preprocessor, model_folder / "ecommerce_preprocessor.pkl")

print("\nE-commerce preprocessing completed successfully!")
print("Original input shape:", X.shape)
print("Processed input shape:", X_processed.shape)
print("Target shape:", y.shape)
print("Target values:", sorted(y.unique()))

print("\nSaved E-commerce preprocessing pipeline successfully!")
