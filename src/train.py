from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)

MODEL_NAME = "google/mt5-small"
MAX_INPUT_LEN = 512
MAX_TARGET_LEN = 128
OUTPUT_DIR = "models/mt5-hindi-summarizer"

print("Loading dataset...")
dataset = load_dataset("ganeshjcs/hindi-article-summarization")

print("Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)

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

print("Tokenizing...")
tokenized = dataset.map(preprocess, batched=True, remove_columns=["inputs", "targets", "template_id", "template_lang"])
tokenized.set_format("torch")

# Use a small subset for quick first training run
train_dataset = tokenized["train"].select(range(5000))
eval_dataset  = tokenized["test"].select(range(500))

data_collator = DataCollatorForSeq2Seq(tokenizer, model=model, padding=True)

training_args = Seq2SeqTrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=3,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=50,
    predict_with_generate=True,
    fp16=False,         # set True if you have a CUDA GPU
    load_best_model_at_end=True,
    report_to="none"
)

trainer = Seq2SeqTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    processing_class=tokenizer,
    data_collator=data_collator,
)

print("Starting training...")
trainer.train()

print(f"\nSaving model to {OUTPUT_DIR}")
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print("Done!")