from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

app = FastAPI()

# Allow frontend (browser) to talk to backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load an AI-text detector model (can change to any HF model you like)
MODEL_NAME = "roberta-base-openai-detector"  # example model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

class TextIn(BaseModel):
    text: str

def predict_ai_probability(text: str) -> float:
    """Return probability (0–100) that text is AI-generated."""
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1).squeeze()
    # Assume index 1 = fake/AI, index 0 = real/human (depends on model; check docs)
    ai_prob = float(probs[1].item()) * 100.0
    return ai_prob

@app.post("/check")
def check_text(data: TextIn):
    text = data.text.strip()
    if not text:
        return {"ai_probability": 0.0, "message": "Empty text"}

    ai_prob = predict_ai_probability(text)
    label = "Likely AI-generated" if ai_prob >= 50 else "Likely human/web text"

    return {
        "ai_probability": ai_prob,
        "label": label,
    }