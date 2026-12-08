
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print(f"Loading model on: {device}")

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Load pretrained model
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16,
)

model = model.to(device)
model.eval()

# Define the fintech extraction task
messages = [
    {
        "role": "system",
        "content": """
You are a fintech transaction extraction assistant.

Extract the following fields:
- transaction_type
- amount
- currency
- issue_category
- transaction_status

Return only valid JSON.

For this exercise:
- Use ACH as the transaction type for ACH payments.
- Treat the dollar symbol as USD.
- Amount must be a numeric value, not a string.
- Use Payment Reversal as the issue category for returned payments.
- Use Returned as the transaction status for returned payments.
"""
    },
    {
        "role": "user",
        "content": """
ACH payment of $1250 was returned because
the beneficiary account was closed.
"""
    }
]

# Convert messages into the model's chat format
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(
    prompt,
    return_tensors="pt"
).to(device)

# Generate prediction
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=120,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

# Extract only newly generated tokens
generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

prediction = tokenizer.decode(
    generated_tokens,
    skip_special_tokens=True
)

print("\nModel prediction:")
print(prediction)

