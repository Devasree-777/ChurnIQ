
def get_retention_recommendations(industry, customer):

    recommendations = []

    # TELECOM RECOMMENDATIONS
    if industry == "telecom":

        if customer.get("Contract") == "Month-to-month":
            recommendations.append(
                "Offer a discount or benefits for choosing a long-term contract."
            )

        if customer.get("MonthlyCharges", 0) > 80:
            recommendations.append(
                "Review the customer's plan and offer a suitable lower-cost option."
            )

        if customer.get("tenure", 0) < 12:
            recommendations.append(
                "Provide onboarding support and first-year customer benefits."
            )

    # E-COMMERCE RECOMMENDATIONS
    elif industry == "ecommerce":

        if customer.get("DaysSinceLastOrder", 0) > 30:
            recommendations.append(
                "Send personalized offers to encourage the customer to shop again."
            )

        if customer.get("SatisfactionScore", 5) < 3:
            recommendations.append(
                "Contact the customer and collect feedback to improve satisfaction."
            )

        if customer.get("Complain", 0) == 1:
            recommendations.append(
                "Resolve the customer's complaint and provide support."
            )

    # BANKING RECOMMENDATIONS
    elif industry == "banking":

        if customer.get("IsActiveMember", 1) == 0:
            recommendations.append(
                "Contact the customer and offer support to improve engagement."
            )

        if customer.get("NumOfProducts", 1) == 1:
            recommendations.append(
                "Review the customer's needs and suggest relevant banking services."
            )

    if not recommendations:
        recommendations.append(
            "Continue regular customer engagement and monitor churn risk."
        )

    return recommendations




# TEST ALL THREE INDUSTRIES

test_customers = {
    "telecom": {
        "Contract": "Month-to-month",
        "MonthlyCharges": 95,
        "tenure": 5
    },

    "ecommerce": {
        "DaysSinceLastOrder": 60,
        "SatisfactionScore": 2,
        "Complain": 1
    },

    "banking": {
        "IsActiveMember": 0,
        "NumOfProducts": 1
    }
}

for industry, customer in test_customers.items():

    results = get_retention_recommendations(
        industry,
        customer
    )

    print("\nINDUSTRY:", industry.upper())
    print("-" * 45)

    for recommendation in results:
        print("-", recommendation)
