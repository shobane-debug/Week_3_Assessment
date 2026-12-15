
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "saved_distilbert_model"

# Load model once
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

# This variable is required by Uvicorn
app = FastAPI(title="Customer Feedback API")


class TextRequest(BaseModel):
    text: str = Field(..., min_length=1)


@app.get("/")
def home():
    return {"message": "API is running successfully"}


@app.post("/predict")
def predict(request: TextRequest):
    text = request.text.strip()

    if not text:
        raise HTTPException(
            status_code=422,
            detail="Text cannot be empty"
        )

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)

    predicted_id = int(probabilities.argmax(dim=1).item())
    confidence = float(probabilities[0][predicted_id].item())

    label = model.config.id2label.get(
        predicted_id, str(predicted_id)
    )

    return {
        "text": text,
        "label": label,
        "confidence": round(confidence, 4)
    }
