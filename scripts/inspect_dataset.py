
import json
from transformers import AutoTokenizer

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

with open("data/train.jsonl", "r", encoding="utf-8") as file:
    example = json.loads(file.readline())

messages = example["messages"]

# Convert conversation into Qwen chat format
formatted_text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=False
)

print("Formatted conversation:")
print(formatted_text)

# Tokenize the formatted conversation
tokens = tokenizer(
    formatted_text,
    return_tensors="pt"
)

print("\nToken count:")
print(tokens["input_ids"].shape[1])

print("\nFirst 30 token IDs:")
print(tokens["input_ids"][0][:30].tolist())

print("\nFirst 30 tokens:")
print(tokenizer.convert_ids_to_tokens(
    tokens["input_ids"][0][:30]
))
print("\nSpecial tokens:")
print(tokenizer.special_tokens_map)

print("\nAssistant message token ID:")
print(tokenizer.convert_tokens_to_ids("assistant"))

print("\nMessage boundary token IDs:")
print("im_start:", tokenizer.convert_tokens_to_ids("<|im_start|>"))
print("im_end:", tokenizer.convert_tokens_to_ids("<|im_end|>"))
