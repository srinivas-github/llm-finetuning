
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_PATH = "models/fintech_lora_adapter"
TEST_FILE = "data/test.jsonl"

FIELDS = [
    "transaction_type",
    "amount",
    "currency",
    "issue_category",
    "transaction_status",
]

CATEGORICAL_FIELDS = [
    "transaction_type",
    "currency",
    "issue_category",
    "transaction_status",
]


ALLOWED_VALUES = {
    "transaction_type": {
        "ACH",
        "Card Payment",
        "Wire Transfer",
    },
    "currency": {
        "USD",
        "EUR",
        "GBP",
    },
    "issue_category": {
        "None",
        "Payment Failure",
        "Payment Reversal",
    },
    "transaction_status": {
        "Completed",
        "Failed",
        "Returned",
        "Reversed",
    },
}



def parse_json_output(text):
    """Parse the first JSON object from model output."""
    text = text.strip()

    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()

    start = text.find("{")
    if start == -1:
        return None

    try:
        result, _ = json.JSONDecoder().raw_decode(text[start:])
        return result if isinstance(result, dict) else None
    except json.JSONDecodeError:
        return None



def is_schema_valid(obj):
    """
    Validate JSON structure, field types,
    and canonical business taxonomy.
    """
    if not isinstance(obj, dict):
        return False

    if set(obj.keys()) != set(FIELDS):
        return False

    if isinstance(obj["amount"], bool):
        return False

    if not isinstance(obj["amount"], (int, float)):
        return False

    for field in CATEGORICAL_FIELDS:

        if not isinstance(obj[field], str):
            return False

        if obj[field] not in ALLOWED_VALUES[field]:
            return False

    return True


def field_matches(field, expected, predicted):
    if field == "amount":
        try:
            return abs(float(expected) - float(predicted)) < 1e-6
        except (TypeError, ValueError):
            return False

    return expected == predicted


def classification_metrics(y_true, y_pred):
    """Calculate macro precision, recall and F1."""
    labels = set(y_true) | set(y_pred)

    precisions = []
    recalls = []
    f1_scores = []

    for label in labels:
        tp = sum(
            t == label and p == label
            for t, p in zip(y_true, y_pred)
        )

        fp = sum(
            t != label and p == label
            for t, p in zip(y_true, y_pred)
        )

        fn = sum(
            t == label and p != label
            for t, p in zip(y_true, y_pred)
        )

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    return {
        "macro_precision": (
            sum(precisions) / len(labels) if labels else 0
        ),
        "macro_recall": (
            sum(recalls) / len(labels) if labels else 0
        ),
        "macro_f1": (
            sum(f1_scores) / len(labels) if labels else 0
        ),
    }


def load_model(mode, device):
    print(f"\nLoading model: {mode}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        dtype=torch.float32,
    )

    if mode == "finetuned":
        model = PeftModel.from_pretrained(
            model,
            ADAPTER_PATH,
        )

    model.to(device)
    model.eval()

    return tokenizer, model


def generate_prediction(tokenizer, model, messages, device):
    prompt_messages = [
        message
        for message in messages
        if message["role"] != "assistant"
    ]

    # Apply chat template and retrieve the tokenized inputs
    tokenized = tokenizer.apply_chat_template(
            prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )

    # Extract actual PyTorch tensors from BatchEncoding
    input_ids = tokenized["input_ids"].to(device)
    attention_mask = tokenized["attention_mask"].to(device)
    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=128,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Extract only newly generated tokens
    generated_ids = output_ids[0][input_ids.shape[-1]:]

    return tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    ).strip()


def evaluate(mode):
    device = (
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    print(f"Using device: {device}")

    tokenizer, model = load_model(mode, device)

    records = []

    with open(TEST_FILE, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                records.append(json.loads(line))

    total = len(records)

    if total == 0:
        raise ValueError("Test dataset is empty")

    print(f"Evaluating {total} test examples")

    output_dir = Path("outputs/evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    prediction_file = (
        output_dir / f"{mode}_predictions.jsonl"
    )

    json_valid_count = 0
    schema_valid_count = 0
    exact_match_count = 0

    field_correct = {
        field: 0 for field in FIELDS
    }

    categorical_true = {
        field: [] for field in CATEGORICAL_FIELDS
    }

    categorical_pred = {
        field: [] for field in CATEGORICAL_FIELDS
    }

    amount_errors = []
    rows = []

    for index, record in enumerate(records, start=1):
        messages = record["messages"]

        expected_text = next(
            message["content"]
            for message in reversed(messages)
            if message["role"] == "assistant"
        )

        expected = json.loads(expected_text)

        raw_prediction = generate_prediction(
            tokenizer,
            model,
            messages,
            device,
        )

        predicted = parse_json_output(raw_prediction)

        json_valid = predicted is not None
        schema_valid = is_schema_valid(predicted)

        json_valid_count += int(json_valid)
        schema_valid_count += int(schema_valid)

        all_fields_correct = True

        for field in FIELDS:
            predicted_value = (
                predicted.get(field)
                if predicted is not None
                else None
            )

            correct = field_matches(
                field,
                expected[field],
                predicted_value,
            )

            field_correct[field] += int(correct)
            all_fields_correct &= correct

            if field in CATEGORICAL_FIELDS:
                categorical_true[field].append(
                    expected[field]
                )

                categorical_pred[field].append(
                    predicted_value
                    if isinstance(predicted_value, str)
                    else "__INVALID__"
                )

            if (
                field == "amount"
                and isinstance(predicted_value, (int, float))
                and not isinstance(predicted_value, bool)
            ):
                amount_errors.append(
                    abs(
                        float(expected[field])
                        - float(predicted_value)
                    )
                )

        exact_match = schema_valid and all_fields_correct

        exact_match_count += int(exact_match)

        user_input = next(
            message["content"]
            for message in messages
            if message["role"] == "user"
        )

        rows.append({
            "example_id": index,
            "input": user_input,
            "expected": expected,
            "raw_prediction": raw_prediction,
            "parsed_prediction": predicted,
            "json_valid": json_valid,
            "schema_valid": schema_valid,
            "exact_match": exact_match,
        })

        print(
            f"Example {index}/{total}: "
            f"JSON valid={json_valid}, "
            f"schema valid={schema_valid}, "
            f"exact match={exact_match}"
        )

    with open(
        prediction_file,
        "w",
        encoding="utf-8",
    ) as file:
        for row in rows:
            file.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )

    summary = {
        "model": mode,
        "total_examples": total,
        "json_valid_rate": json_valid_count / total,
        "schema_valid_rate": schema_valid_count / total,
        "exact_match_accuracy": exact_match_count / total,
        "field_accuracy": {
            field: field_correct[field] / total
            for field in FIELDS
        },
        "categorical_metrics": {
            field: classification_metrics(
                categorical_true[field],
                categorical_pred[field],
            )
            for field in CATEGORICAL_FIELDS
        },
        "amount_mae": (
            sum(amount_errors) / len(amount_errors)
            if amount_errors else None
        ),
        "amount_mae_valid_predictions": len(amount_errors),
        "prediction_file": str(prediction_file),
    }

    summary_file = output_dir / f"{mode}_metrics.json"

    with open(
        summary_file,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2)

    print("\n========== EVALUATION RESULTS ==========")
    print(json.dumps(summary, indent=2))

    print(f"\nSaved predictions: {prediction_file}")
    print(f"Saved metrics: {summary_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["baseline", "finetuned"],
        required=True,
    )

    args = parser.parse_args()

    evaluate(args.mode)

