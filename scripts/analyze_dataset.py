
import json
from collections import Counter
from pathlib import Path

SPLITS = ["train", "validation", "test"]

FIELDS = [
    "transaction_type",
    "issue_category",
    "transaction_status",
    "currency",
]


def load_records(split):
    records = []

    path = Path("data") / f"{split}.jsonl"

    with open(path, encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue

            record = json.loads(line)

            messages = record.get("messages")

            if messages is None:
                messages = (
                    record["prompt"] + record["completion"]
                )

            user_input = next(
                m["content"]
                for m in messages
                if m["role"] == "user"
            )

            assistant_output = next(
                m["content"]
                for m in reversed(messages)
                if m["role"] == "assistant"
            )

            records.append({
                "input": user_input,
                "output": json.loads(assistant_output),
            })

    return records


datasets = {
    split: load_records(split)
    for split in SPLITS
}

for split, records in datasets.items():

    print(f"\n{'=' * 65}")
    print(f"{split.upper()} DATASET")
    print(f"Total records: {len(records)}")
    print(f"{'=' * 65}")

    for field in FIELDS:

        counts = Counter(
            record["output"][field]
            for record in records
        )

        print(f"\n{field.upper()}")

        for label, count in sorted(counts.items()):
            percentage = count / len(records) * 100

            print(
                f"  {label:<25} "
                f"{count:>3} "
                f"({percentage:5.1f}%)"
            )


print("\n" + "=" * 65)
print("TRAINING LABEL COVERAGE VS TEST")
print("=" * 65)

for field in FIELDS:

    train_labels = {
        record["output"][field]
        for record in datasets["train"]
    }

    test_labels = {
        record["output"][field]
        for record in datasets["test"]
    }

    missing = test_labels - train_labels

    print(f"\n{field}:")
    print("Training labels:", sorted(train_labels))
    print("Test labels:", sorted(test_labels))
    print("Test labels missing from training:", sorted(missing))

