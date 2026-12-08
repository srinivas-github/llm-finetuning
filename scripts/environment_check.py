import torch
import peft
import transformers
import datasets
import trl
import accelerate

print("Environment verification...")
print("---------------------------")

print("Pytorch: ", torch.__version__)
print("Transformers:", transformers.__version__)
print("PEFT:", peft.__version__)
print("Datasets:", datasets.__version__)
print("TRL:", trl.__version__)
print("Accelerate:", accelerate.__version__)

print("\nMPS available:", torch.backends.mps.is_available())

if torch.backends.mps.is_available():
    device = torch.device("mps")

    a = torch.randn(1000, 1000, device=device)
    b = torch.randn(1000, 1000, device=device)

    result = torch.matmul(a, b)

    print("GPU operation successful!")
    print("Device:", result.device)
    print("Result shape:", result.shape)


