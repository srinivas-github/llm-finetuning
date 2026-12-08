import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

# Select Apple MPS when available
device = "mps" if torch.backends.mps.is_available() else "cpu"

print(f"Loading model on: {device}")

# Load Tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Load Model
model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16 if device == "mps" else troch.float32
        )

model = model.to(device)
model.eval()

print("Model loaded Successfully")

messages = [
        {
            "role": "system",
            "content": """
            You are a financial transaction classification assistant,

            Extract the following fields:
            - transaction_type
            - amount
            - currency
            - issue_category
            - transaction_status

            Return only valid JSON.
            If a field is unavailable, return null.
            """
        },
        {
            "role": "user",
            "content": """
            Classify this transaction:

            ACH payment of $1250 was returned because
            the beneficiary account was closed.
            """
        }
        ]

# Convert conversation into model's expeccted input format
prompt = tokenizer.apply_chat_template (
        messages,
        tokenize=False,
        add_generation_prompt=True
        )

inputs = tokenizer(
        prompt,
        return_tensors="pt"
        ).to(device)

# Run inferrence
with torch.no_grad():
    outputs = model.generate(
            **inputs,
            max_new_tokens=200,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
            )
# Extract only newly generated tokens
generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
        )

print("\nModel Prediction:")
print(response)
