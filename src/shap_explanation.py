
import shap
import pandas as pd
import matplotlib.pyplot as plt


def explain_customer(model, customer_data, industry):

    # Get the preprocessing and classification steps
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    # Transform customer input
    transformed_customer = preprocessor.transform(customer_data)

    # Get feature names
    feature_names = preprocessor.get_feature_names_out()

    # Select the appropriate SHAP explainer
    if industry in ["Telecom", "E-commerce"]:
        explainer = shap.LinearExplainer(
            classifier,
            transformed_customer
        )

    else:
        explainer = shap.TreeExplainer(classifier)

    # Calculate SHAP values
    shap_values = explainer(transformed_customer)

    # Select churn class (class 1) for binary classification
    if len(shap_values.shape) == 3:
        shap_values = shap_values[:, :, 1]

    # Create explanation
    explanation = shap.Explanation(
        values=shap_values.values[0],
        base_values=shap_values.base_values[0],
        data=transformed_customer[0],
        feature_names=feature_names
    )

    # Display feature importance
    plt.figure(figsize=(10, 6))

    shap.plots.waterfall(
        explanation,
        max_display=10,
        show=False
    )

    plt.tight_layout()

    return plt.gcf()
