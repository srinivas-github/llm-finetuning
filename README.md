# LLM Fine-Tuning: Fintech Transaction Extraction

A hands-on implementation of supervised fine-tuning (SFT) using
parameter-efficient fine-tuning (PEFT) and LoRA.

The project explores how an instruction-tuned language model can be
adapted to extract structured transaction information from fintech
payment descriptions.

## Overview

The goal is to convert natural-language transaction descriptions into
a consistent JSON representation.

### Example

**Input**

ACH payment of $1,250 was returned because the beneficiary account was closed.

**Expected output**

```json
{
  "transaction_type": "ACH",
  "amount": 1250.00,
  "currency": "USD",
  "issue_category": "Payment Reversal",
  "transaction_status": "Returned"
}

Technical Stack
- Python 3.11
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- TRL
- PEFT
- LoRA
- Apple Metal Performance Shaders (MPS)

Base Model
Qwen/Qwen2.5-0.5B-Instruct

Key Topics
- LLM inference and autoregressive generation
- Tokenization and chat templates
- Supervised Fine-Tuning (SFT)
- Dataset preparation using JSONL
- Training, validation and test splits
- Hyperparameter optimization
- Learning rate and scheduling
- Batch size and gradient accumulation
- Training loss and validation loss
- Overfitting and early stopping
- Parameter-Efficient Fine-Tuning (PEFT)
- Low-Rank Adaptation (LoRA)
- Model inference after fine-tuning
- Model evaluation and error analysis


Project Structure

llm-finetuning/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── train.jsonl
│   ├── validation.jsonl
│   ├── test.jsonl
│   ├── sft_train.jsonl
│   ├── sft_validation.jsonl
│   └── sft_test.jsonl
├── docs/
│   ├── LLM_Fine_Tuning_Study_Notes_Part_1.pdf
│   └── vectorDB.png
├── scripts/
│   ├── environment_check.py
│   ├── baseline_inference.py
│   ├── qwen_inference.py
│   ├── prepare_dataset.py
│   ├── inspect_dataset.py
│   ├── prepare_sft_data.py
│   ├── train_lora.py
│   ├── load_model_gen_prediction.py
│   └── validate_prediction.py
├── models/
└── outputs/


Environment Setup

python3.11 -m venv .venv
source .venv/bin/activate

Install dependencies:
pip install --upgrade pip
pip install -r requirements.txt

Verify the environment:
python scripts/environment_check.py

Running the Project:
Run commands from the repository root.
1. Baseline inference:
python scripts/baseline_inference.py

2. Prepare the dataset
python scripts/prepare_dataset.py

3. Inspect tokenization and dataset
python scripts/inspect_dataset.py

4. Prepare SFT data
python scripts/prepare_sft_data.py

5. Train the LoRA adapter:
python scripts/train_lora.py

6. Validate predictions:
python scripts/validate_prediction.py

Initial Fine-Tuning Experiment:
he first experiment used:
Parameter	Value
Base model	Qwen2.5-0.5B-Instruct
Fine-tuning method	LoRA
LoRA rank	8
LoRA alpha	16
LoRA dropout	0.05
Target modules	q_proj, v_proj
Per-device batch size	1
Gradient accumulation	4
Effective batch size	4
Epochs	3
Learning rate	0.0001
Optimizer	AdamW

Initial Training Results
Metric	Result
Training loss	0.2104
Validation loss	0.1191
Mean token accuracy	96.81%
Training runtime	36.70 seconds

These are initial training diagnostics from a small synthetic dataset.
Token accuracy is not equivalent to transaction-level or field-level
accuracy. Further held-out evaluation is required before drawing
conclusions about generalization.
Dataset
The current dataset contains 84 synthetic examples:
- Training: 60
- Validation: 12
- Test: 12
The examples cover transaction descriptions and structured extraction.
They are intended for experimentation and learning, not production
financial processing.
Current Limitations and Future Work
- Expand dataset size and linguistic diversity.
- Evaluate JSON validity and exact-match accuracy.
- Measure field-level precision, recall and F1.
- Compare baseline and fine-tuned model performance.
- Experiment with LoRA ranks and training hyperparameters.
- Investigate QLoRA and quantization.
- Explore retrieval-augmented generation (RAG).
- Evaluate inference latency and resource consumption.
- Investigate production deployment and monitoring.
Disclaimer
This repository is an educational and experimental implementation.
It does not provide financial advice or a production-ready financial
transaction processing system.
EOF


### Step 11 — Create requirements.txt

```bash
cat > requirements.txt <<'EOF'
torch==2.15.0
transformers==5.26.0
peft==0.22.0
datasets==5.2.0
trl==1.19.0
accelerate==1.16.0
EOF




