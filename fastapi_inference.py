# fastapi_inference.py
# Run: uvicorn fastapi_inference:app --host 0.0.0.0 --port 8000

from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import numpy as np
from functools import lru_cache

app = FastAPI(title="Intent Classifier API")


class PredictRequest(BaseModel):
    texts: list


# HuggingFace model repo
HF_MODEL = "afridi15/customer-support-intents"


# 🔥 Lazy load model (prevents Railway timeout)
@lru_cache()
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(HF_MODEL)
    model.eval()
    return tokenizer, model


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    tokenizer, model = load_model()  # Load model at runtime, not build time

    enc = tokenizer(
        req.texts,
        truncation=True,
        padding=True,
        return_tensors="pt"
    )

    with torch.no_grad():
        out = model(**enc)

    probs = torch.nn.functional.softmax(out.logits, dim=-1).cpu().numpy()
    preds = np.argmax(probs, axis=1).tolist()
    scores = probs.max(axis=1).tolist()

    return {"preds": preds, "scores": scores}



# # fastapi_inference.py
# # Simple FastAPI app to serve the intent classifier.
# # Run: uvicorn fastapi_inference:app --host 0.0.0.0 --port 8000
# from fastapi import FastAPI
# from pydantic import BaseModel
# from transformers import AutoTokenizer, AutoModelForSequenceClassification
# import torch
# import numpy as np

# app = FastAPI(title="Intent Classifier API")

# class PredictRequest(BaseModel):
#     texts: list
    
# # #For Local
# # MODEL_PATH = "./saved_intent_model"

# # tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
# # model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
# # model.eval()


# # Load model - change path to your saved model directory
# HF_MODEL = "afridi15/customer-support-intents"

# tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
# model = AutoModelForSequenceClassification.from_pretrained(HF_MODEL)
# model.eval()

# @app.get("/health")
# def health():
#     return {"status":"ok"}

# @app.post("/predict")
# def predict(req: PredictRequest):
#     enc = tokenizer(req.texts, truncation=True, padding=True, return_tensors='pt')
#     with torch.no_grad():
#         out = model(**enc)
#     probs = torch.nn.functional.softmax(out.logits, dim=-1).cpu().numpy()
#     preds = np.argmax(probs, axis=1).tolist()
#     scores = probs.max(axis=1).tolist()
#     return {"preds": preds, "scores": scores}
