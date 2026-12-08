
import json
from pathlib import Path

DATA_DIR = Path("data")


def convert_record(record):
    messages = record["messages"]

    assert len(messages) == 3
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert messages[2]["role"] == "assistant"

    return {
        "prompt": messages[:2],
        "completion": [messages[2]]
    }


for split in ["train", "validation", "test"]:
    source = DATA_DIR / f"{split}.jsonl"
    destination = DATA_DIR / f"sft_{split}.jsonl"

    count = 0

    with source.open(encoding="utf-8") as infile, \
         destination.open("w", encoding="utf-8") as outfile:

        for line in infile:
            record = json.loads(line)
            converted = convert_record(record)

            outfile.write(
                json.dumps(converted, ensure_ascii=False) + "\n"
            )
            count += 1

    print(f"{split}: {count} records -> {destination}")

print("\nSFT dataset conversion completed!")

