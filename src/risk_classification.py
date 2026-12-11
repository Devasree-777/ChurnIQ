
def classify_churn_risk(probability):

    if probability < 0.30:
        return "Low Risk"

    elif probability < 0.70:
        return "Medium Risk"

    else:
        return "High Risk"


# Test the risk classification
test_probabilities = [0.15, 0.45, 0.85]

print("CUSTOMER CHURN RISK CLASSIFICATION")
print("=" * 40)

for probability in test_probabilities:

    risk = classify_churn_risk(probability)

    print(
        f"Churn Probability: {probability * 100:.0f}%"
        f" | Risk Level: {risk}"
    )
