from datasets import load_dataset

print("Loading Hindi summarization dataset...")
dataset = load_dataset("ganeshjcs/hindi-article-summarization")

print(dataset)

print("\n--- Sample Input (Article with prompt) ---")
print(dataset["train"][0]["inputs"][:500])

print("\n--- Sample Target (Summary) ---")
print(dataset["train"][0]["targets"])

print("\n--- Dataset Stats ---")
print(f"Train samples: {len(dataset['train'])}")
print(f"Test samples:  {len(dataset['test'])}")