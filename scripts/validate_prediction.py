import json
prediction = """
{
    "transaction_type": "ACH",
    "amount": "1250",
    "transaction_status": "Returned"
}
"""
try:
    parsed = json.loads(prediction)
    required_fields = [ 
                       "transaction_type",
                       "amount",
                       "transaction_status"
                       ]
    for field in required_fields:
        if field not in parsed:
            raise ValueError(f"Missing field: {field}")

    if not isinstance(parsed["amount"], (int, float)):
        raise ValueError("Amount must be numeric")

    print("valid prediction")
    print(parsed)

except (json.JSONDecodeError, ValueError) as error:
    print("Invalid Prediction:", error)

