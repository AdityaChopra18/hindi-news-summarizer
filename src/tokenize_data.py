from datasets import load_dataset
from transformers import AutoTokenizer

MODEL_NAME = "google/mt5-small"
MAX_INPUT_LEN = 512
MAX_TARGET_LEN = 128

print("Loading dataset...")
dataset = load_dataset("ganeshjcs/hindi-article-summarization")

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def preprocess(examples):
    inputs = tokenizer(
        examples["inputs"],
        max_length=MAX_INPUT_LEN,
        truncation=True,
        padding="max_length"
    )
    targets = tokenizer(
        examples["targets"],
        max_length=MAX_TARGET_LEN,
        truncation=True,
        padding="max_length"
    )
    inputs["labels"] = targets["input_ids"]
    return inputs

print("Tokenizing dataset (this may take a few minutes)...")
tokenized = dataset.map(preprocess, batched=True, remove_columns=["inputs", "targets", "template_id", "template_lang"])

print("\nTokenized dataset:")
print(tokenized)
print("\nSample input_ids (first 10 tokens):", tokenized["train"][0]["input_ids"][:10])
print("Sample labels  (first 10 tokens):", tokenized["train"][0]["labels"][:10])
print("\nTokenization complete!")