
import json
import random
from pathlib import Path

random.seed(42)

OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)

# Explicitly defined synthetic transaction scenarios.
SCENARIOS = {
    "ACH": {
        "Completed": [
            "was processed successfully",
            "was completed successfully",
            "was settled successfully",
            "was credited to the beneficiary account",
            "was processed without any issues",
            "was successfully transferred",
            "was confirmed as completed"
        ],
        "Failed": [
            "failed because the beneficiary account was invalid",
            "failed due to insufficient funds",
            "could not be processed because the account was inactive",
            "failed because the bank rejected the request",
            "was declined due to invalid account details",
            "failed during bank processing",
            "could not be completed due to a processing error"
        ],
        "Returned": [
            "was returned because the beneficiary account was closed",
            "was returned by the receiving bank",
            "was returned due to invalid beneficiary details",
            "was returned because the account was inactive",
            "was returned following bank rejection",
            "was returned because the recipient account did not exist",
            "was returned due to a payment processing issue"
        ],
        "Reversed": [
            "was reversed after a duplicate debit was identified",
            "was reversed following a confirmed duplicate payment",
            "was reversed by the bank",
            "was reversed after a processing error",
            "was reversed following an incorrect debit",
            "was reversed after the original transaction was disputed",
            "was reversed due to an erroneous debit"
        ]
    },
    "Wire Transfer": {
        "Completed": [
            "was successfully delivered to the beneficiary",
            "was processed and confirmed by the receiving bank",
            "was completed successfully",
            "was credited to the recipient account",
            "was settled successfully",
            "was confirmed by the beneficiary bank",
            "was transferred successfully"
        ],
        "Failed": [
            "failed because the recipient bank rejected the transfer",
            "failed due to incorrect beneficiary details",
            "could not be processed because the account was invalid",
            "failed due to a bank processing error",
            "was rejected by the receiving bank",
            "failed because the recipient account was inactive",
            "could not be completed due to invalid bank details"
        ],
        "Returned": [
            "was returned by the receiving bank",
            "was returned because the beneficiary account was closed",
            "was returned due to incorrect recipient details",
            "was returned following bank rejection",
            "was returned because the recipient account was invalid",
            "was returned due to compliance review",
            "was returned after the beneficiary bank rejected it"
        ],
        "Reversed": [
            "was reversed after a duplicate transfer was identified",
            "was reversed following a confirmed duplicate payment",
            "was reversed due to an erroneous transfer",
            "was reversed by the originating bank",
            "was reversed after a processing error",
            "was reversed following an incorrect debit",
            "was reversed after the transfer was disputed"
        ]
    },
    "Card Payment": {
        "Completed": [
            "was approved successfully by the card network",
            "was completed successfully",
            "was authorized and settled",
            "was processed successfully by the merchant",
            "was confirmed as successful",
            "was settled without any issues",
            "was approved and completed"
        ],
        "Failed": [
            "was declined due to insufficient funds",
            "failed because the card was expired",
            "was declined by the issuing bank",
            "failed because the card limit was exceeded",
            "was rejected due to an invalid card",
            "was declined because authentication failed",
            "failed during payment authorization"
        ],
        "Returned": [
            "was refunded by the merchant",
            "was returned following a merchant refund",
            "was refunded after the purchase was cancelled",
            "was returned following a confirmed refund",
            "was refunded because the order was cancelled",
            "was returned after the merchant processed a refund",
            "was refunded following a customer return"
        ],
        "Reversed": [
            "was reversed after a duplicate charge was identified",
            "was reversed following an authorization error",
            "was reversed after a duplicate transaction",
            "was reversed by the issuing bank",
            "was reversed following a disputed charge",
            "was reversed after an incorrect card debit",
            "was reversed due to a payment processing error"
        ]
    }
}

ISSUE_CATEGORY = {
    "Completed": "None",
    "Failed": "Payment Failure",
    "Returned": "Payment Reversal",
    "Reversed": "Payment Reversal"
}

CURRENCIES = [
    ("USD", "$"),
    ("EUR", "€"),
    ("GBP", "£")
]

AMOUNTS = [1250, 450, 89, 2300, 750, 150, 980]

BENEFICIARIES = [
    "ABC Services",
    "Global Traders",
    "Acme Solutions",
    "Northstar Ltd",
    "Bright Finance",
    "Metro Supplies",
    "Summit Technologies"
]


def create_example(transaction_type, status, index):
    currency, symbol = CURRENCIES[index % len(CURRENCIES)]
    amount = AMOUNTS[index]
    beneficiary = BENEFICIARIES[index]

    description = SCENARIOS[transaction_type][status][index]

    user_message = (
        f"{transaction_type} of {symbol}{amount} "
        f"for {beneficiary} {description}."
    )

    expected_output = {
        "transaction_type": transaction_type,
        "amount": float(amount),
        "currency": currency,
        "issue_category": ISSUE_CATEGORY[status],
        "transaction_status": status
    }

    return {
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a fintech transaction extraction assistant. "
                    "Extract the transaction information and return only "
                    "a JSON object with these fields: transaction_type, "
                    "amount, currency, issue_category, transaction_status. "
                    "Use the canonical labels provided by the task. "
                    "The amount must be numeric."
                )
            },
            {
                "role": "user",
                "content": user_message
            },
            {
                "role": "assistant",
                "content": json.dumps(expected_output)
            }
        ]
    }


def validate_example(example):
    messages = example["messages"]

    assert len(messages) == 3
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert messages[2]["role"] == "assistant"

    answer = json.loads(messages[2]["content"])

    required_fields = {
        "transaction_type",
        "amount",
        "currency",
        "issue_category",
        "transaction_status"
    }

    assert set(answer.keys()) == required_fields
    assert isinstance(answer["amount"], (int, float))
    assert answer["transaction_type"] in SCENARIOS
    assert answer["transaction_status"] in ISSUE_CATEGORY
    assert answer["issue_category"] == ISSUE_CATEGORY[
        answer["transaction_status"]
    ]
    assert answer["currency"] in {"USD", "EUR", "GBP"}


# Generate seven examples for each transaction type/status combination.
splits = {
    "train": [],
    "validation": [],
    "test": []
}

for transaction_type, statuses in SCENARIOS.items():
    for status in statuses:
        examples = [
            create_example(transaction_type, status, i)
            for i in range(7)
        ]

        # Five training examples, one validation, one test.
        splits["train"].extend(examples[:5])
        splits["validation"].append(examples[5])
        splits["test"].append(examples[6])


# Shuffle each split independently.
for examples in splits.values():
    random.shuffle(examples)

# Validate and write JSONL files.
for split_name, examples in splits.items():
    for example in examples:
        validate_example(example)

    file_path = OUTPUT_DIR / f"{split_name}.jsonl"

    with file_path.open("w", encoding="utf-8") as file:
        for example in examples:
            file.write(json.dumps(example, ensure_ascii=False) + "\n")

    print(f"{split_name}: {len(examples)} examples -> {file_path}")

print("\nDataset generation completed successfully!")
print("Total examples:", sum(len(x) for x in splits.values()))

