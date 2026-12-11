
import pandas as pd
import joblib
import shap

from pathlib import Path
from sklearn.model_selection import train_test_split

# Project folder
project_folder = Path(__file__).resolve().parent.parent

# Load telecom dataset
df = pd.read_csv(
    project_folder / "datasets" / "telecom_churn_cleaned.csv"
)

# Separate input and target
X = df.drop(columns=["Churn", "customerID"])
y = df["Churn"].map({"No": 0, "Yes": 1})

# Recreate training and testing split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load trained model
model = joblib.load(
    project_folder / "models" / "logistic_regression_telecom.pkl"
)

# Select a small sample for SHAP
sample = X_test.sample(
    n=100,
    random_state=42
)

# Get preprocessing pipeline
preprocessor = model.named_steps["preprocessor"]

# Transform sample data
transformed_sample = preprocessor.transform(sample)

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# Convert transformed data into DataFrame
if hasattr(transformed_sample, "toarray"):
    transformed_sample = transformed_sample.toarray()

transformed_df = pd.DataFrame(
    transformed_sample,
    columns=feature_names
)

# Get trained Logistic Regression model
classifier = model.named_steps["classifier"]

# Create SHAP explainer
explainer = shap.LinearExplainer(
    classifier,
    transformed_df
)

# Calculate SHAP values
shap_values = explainer(transformed_df)

# Save SHAP summary plot
visualization_folder = project_folder / "visualizations"
visualization_folder.mkdir(exist_ok=True)

shap.plots.beeswarm(
    shap_values,
    show=False
)

import matplotlib.pyplot as plt

plt.savefig(
    visualization_folder / "telecom_shap_summary.png",
    bbox_inches="tight"
)

plt.close()

print("SHAP analysis completed successfully!")
print("SHAP summary saved:")
print(visualization_folder / "telecom_shap_summary.png")
