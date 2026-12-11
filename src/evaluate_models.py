
import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# Project folder
project_folder = Path(__file__).resolve().parent.parent
model_folder = project_folder / "models"
dataset_folder = project_folder / "datasets"

# Industry configuration
industries = {
    "Telecom": {
        "dataset": "telecom_churn_cleaned.csv",
        "target": "Churn",
        "drop": ["customerID"],
        "positive": "Yes"
    },
    "E-commerce": {
        "dataset": "ecommerce_churn_cleaned.csv",
        "target": "ChurnStatus",
        "drop": [],
        "positive": 1
    },
    "Banking": {
        "dataset": "banking_churn_cleaned.csv",
        "target": "Exited",
        "drop": [],
        "positive": 1
    }
}

algorithms = [
    "logistic_regression",
    "decision_tree",
    "random_forest"
]

results = []

# Evaluate every model
for industry, config in industries.items():

    print("\n" + "#" * 55)
    print(industry.upper(), "MODEL EVALUATION")
    print("#" * 55)

    # Load dataset
    df = pd.read_csv(
        dataset_folder / config["dataset"]
    )

    # Separate input and target
    X = df.drop(
        columns=[config["target"]] + config["drop"]
    )

    y = df[config["target"]]

    # Convert telecom target into 0 and 1
    if industry == "Telecom":
        y = y.map({"No": 0, "Yes": 1})

    # Use the same split settings as training
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Evaluate three algorithms
    for algorithm in algorithms:

        model_name = f"{algorithm}_{industry.lower().replace('-', '').replace(' ', '_')}.pkl"

        model_path = model_folder / model_name

        model = joblib.load(model_path)

        predictions = model.predict(X_test)
        probabilities = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )
        auc = roc_auc_score(y_test, probabilities)

        cm = confusion_matrix(y_test, predictions)

        results.append({
            "Industry": industry,
            "Model": algorithm.replace("_", " ").title(),
            "Accuracy": round(accuracy * 100, 2),
            "Precision": round(precision * 100, 2),
            "Recall": round(recall * 100, 2),
            "F1 Score": round(f1 * 100, 2),
            "ROC AUC": round(auc * 100, 2)
        })

        print("\nModel:", algorithm.replace("_", " ").title())
        print("Accuracy:", round(accuracy * 100, 2), "%")
        print("Precision:", round(precision * 100, 2), "%")
        print("Recall:", round(recall * 100, 2), "%")
        print("F1 Score:", round(f1 * 100, 2), "%")
        print("ROC AUC:", round(auc * 100, 2), "%")

        print("\nConfusion Matrix:")
        print(cm)

        print("\nClassification Report:")
        print(classification_report(
            y_test,
            predictions,
            zero_division=0
        ))

# Create final comparison table
results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("FINAL MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

# Save evaluation results
results_path = project_folder / "model_evaluation_results.csv"

results_df.to_csv(results_path, index=False)

print("\nEvaluation results saved successfully!")
print("File:", results_path)
