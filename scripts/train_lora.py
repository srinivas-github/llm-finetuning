
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, TaskType
from trl import SFTConfig, SFTTrainer

# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

OUTPUT_DIR = "outputs/fintech_lora"
ADAPTER_DIR = "models/fintech_lora_adapter"

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)

print(f"Training device: {device}")

# --------------------------------------------------
# 2. Load tokenizer
# --------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

tokenizer.padding_side = "right"

# --------------------------------------------------
# 3. Load pretrained model
# --------------------------------------------------

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    dtype=torch.float16
)

model.config.use_cache = False

print("Base model loaded.")

# --------------------------------------------------
# 4. Configure LoRA
# --------------------------------------------------

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

# --------------------------------------------------
# 5. Load datasets
# --------------------------------------------------

dataset = load_dataset(
    "json",
    data_files={
        "train": "data/sft_train.jsonl",
        "validation": "data/sft_validation.jsonl"
    }
)

train_dataset = dataset["train"]
validation_dataset = dataset["validation"]

print("Training examples:", len(train_dataset))
print("Validation examples:", len(validation_dataset))

# --------------------------------------------------
# 6. Configure SFT training
# --------------------------------------------------

training_args = SFTConfig(
    output_dir=OUTPUT_DIR,

    num_train_epochs=3,

    per_device_train_batch_size=1,
    per_device_eval_batch_size=1,

    gradient_accumulation_steps=4,

    learning_rate=1e-4,

    logging_steps=1,

    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,

    completion_only_loss=True,

    max_length=512,

    fp16=False,
    bf16=False,

    optim="adamw_torch",

    report_to="none",

    dataloader_num_workers=0,
    dataloader_pin_memory=False,

    seed=42
)

# --------------------------------------------------
# 7. Initialize SFTTrainer
# --------------------------------------------------

trainer = SFTTrainer(
    model=model,
    args=training_args,

    train_dataset=train_dataset,
    eval_dataset=validation_dataset,

    processing_class=tokenizer,

    peft_config=lora_config
)

# --------------------------------------------------
# 8. Inspect trainable parameters
# --------------------------------------------------

print("\nLoRA parameter summary:")
trainer.model.print_trainable_parameters()

# --------------------------------------------------
# 9. Train
# --------------------------------------------------

print("\nStarting supervised fine-tuning...")

train_result = trainer.train()

print("\nTraining completed!")

print("Training metrics:")
print(train_result.metrics)

# --------------------------------------------------
# 10. Save adapter
# --------------------------------------------------

trainer.model.save_pretrained(ADAPTER_DIR)
tokenizer.save_pretrained(ADAPTER_DIR)

print(f"\nLoRA adapter saved to: {ADAPTER_DIR}")

# --------------------------------------------------
# 11. Final validation
# --------------------------------------------------

validation_metrics = trainer.evaluate()

print("\nFinal validation metrics:")
print(validation_metrics)

