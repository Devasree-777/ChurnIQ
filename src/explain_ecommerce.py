
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split

# Project folder
project_folder = Path(__file__).resolve().parent.parent

# Load E-commerce dataset
df = pd.read_csv(
    project_folder / "datasets" / "ecommerce_churn_cleaned.csv"
)

# Separate input and target
X = df.drop(columns=["ChurnStatus"])
y = df["ChurnStatus"]

# Recreate training and testing split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load trained Logistic Regression model
model = joblib.load(
    project_folder / "models" / "logistic_regression_ecommerce.pkl"
)

# Select 100 test customers
sample = X_test.sample(
    n=100,
    random_state=42
)

# Get preprocessing pipeline
preprocessor = model.named_steps["preprocessor"]

# Transform customer data
transformed_sample = preprocessor.transform(sample)

# Get transformed feature names
feature_names = preprocessor.get_feature_names_out()

# Convert transformed data if it is sparse
if hasattr(transformed_sample, "toarray"):
    transformed_sample = transformed_sample.toarray()

# Create DataFrame
transformed_df = pd.DataFrame(
    transformed_sample,
    columns=feature_names
)

# Get Logistic Regression classifier
classifier = model.named_steps["classifier"]

# Create SHAP explainer
explainer = shap.LinearExplainer(
    classifier,
    transformed_df
)

# Calculate SHAP values
shap_values = explainer(transformed_df)

# Create visualizations folder
visualization_folder = project_folder / "visualizations"
visualization_folder.mkdir(exist_ok=True)

# Generate SHAP summary plot
shap.plots.beeswarm(
    shap_values,
    show=False
)

# Save graph
plt.savefig(
    visualization_folder / "ecommerce_shap_summary.png",
    bbox_inches="tight"
)

plt.close()

print("E-commerce SHAP analysis completed successfully!")
print("SHAP summary saved:")
print(visualization_folder / "ecommerce_shap_summary.png")
