
import pandas as pd
from pathlib import Path
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score, classification_report

# Project folder
project_folder = Path(__file__).resolve().parent.parent

# Load dataset
file_path = project_folder / "datasets" / "telecom_churn_cleaned.csv"
df = pd.read_csv(file_path)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Separate input and target
X = df.drop(columns=["Churn", "customerID"])
y = df["Churn"].map({"No": 0, "Yes": 1})

# Identify column types
categorical_columns = X.select_dtypes(include=["object", "str"]).columns.tolist()
numerical_columns = X.select_dtypes(include=["number"]).columns.tolist()

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training records:", X_train.shape[0])
print("Testing records:", X_test.shape[0])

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

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# Define models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, random_state=42
    )
}

# Create model folder
model_folder = project_folder / "models"
model_folder.mkdir(exist_ok=True)

# Train and evaluate models
for name, model in models.items():

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    full_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model)
    ])

    full_pipeline.fit(X_train, y_train)

    predictions = full_pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("Accuracy:", round(accuracy * 100, 2), "%")
    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    # Save trained pipeline
    filename = name.lower().replace(" ", "_") + "_telecom.pkl"

    joblib.dump(
        full_pipeline,
        model_folder / filename
    )

    print("Model saved:", filename)

print("\nTelecom model training completed successfully!")
