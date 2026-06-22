import gradio as gr
import re, torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

MODEL_NAME = "Aditya1808/hindi-news-summarizer"  # loads from HuggingFace
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
model.eval()

def summarize(text):
    if not text.strip():
        return "कृपया कोई लेख दर्ज करें।"
    prompt = f"इस के लिए एक सारांश बनाएं: {text}"
    inputs = tokenizer(prompt, return_tensors="pt", max_length=256, truncation=True)
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=64, num_beams=4, early_stopping=True)
    result = tokenizer.decode(output[0], skip_special_tokens=True)
    return re.sub(r"<extra_id_\d+>:?\s*", "", result).strip()

gr.Interface(
    fn=summarize,
    inputs=gr.Textbox(lines=8, placeholder="यहाँ हिंदी लेख पेस्ट करें...", label="हिंदी लेख"),
    outputs=gr.Textbox(label="सारांश"),
    title="हिंदी समाचार सारांशकर्ता",
    description="mT5 मॉडल द्वारा संचालित हिंदी समाचार लेखों का स्वचालित सारांश",
).launch()