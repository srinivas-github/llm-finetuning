from transformers import pipeline

# Load a small pretrained language model
generator = pipeline("text-generation", model="gpt2")
prompt = """
Classify this fintech transaction:
ACH payment of $1250 was returned because
the beneficiary account was closed.

Transactio Status:
"""

result = generator(
         prompt,
         max_new_tokens=50,
         do_sample=False,
         pad_token_id=generator.tokenizer.eos_token_id
         )

print(result[0]["generated_text"])

