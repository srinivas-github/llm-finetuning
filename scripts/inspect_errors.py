
import json

from pathlib import Path

PREDICTION_FILES = {
    "baseline": "outputs/evaluation/baseline_predictions.jsonl",
    "finetuned": "outputs/evaluation/finetuned_predictions.jsonl",
}


def inspect_predictions(model_name, file_path):
    print(f"\n{'=' * 70}")
    print(f"{model_name.upper()} PREDICTION ERRORS")
    print(f"{'=' * 70}")

    with open(file_path, encoding="utf-8") as file:
        records = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    for record in records:
        if record["exact_match"]:
            continue

        expected = record["expected"]
        predicted = record["parsed_prediction"]

        print(f"\nExample: {record['example_id']}")
        print(f"Input: {record['input']}")

        print("\nIncorrect fields:")

        for field, expected_value in expected.items():
            predicted_value = (
                predicted.get(field)
                if predicted is not None
                else None
            )

            if expected_value != predicted_value:
                print(
                    f"  {field}: "
                    f"Expected={expected_value!r}, "
                    f"Predicted={predicted_value!r}"
                )


if __name__ == "__main__":
    for model_name, file_path in PREDICTION_FILES.items():
        if Path(file_path).exists():
            inspect_predictions(model_name, file_path)
        else:
            print(f"Missing prediction file: {file_path}")

