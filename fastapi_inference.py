# fastapi_inference.py

from fastapi import FastAPI
from pydantic import BaseModel
import torch
import numpy as np
from functools import lru_cache

app = FastAPI(title="Customer Support Intent Classifier API")

HF_MODEL = "vineetsharma/customer-support-intent-albert"


class PredictRequest(BaseModel):
    texts: list[str]


# Lazy load model ONCE (during first request)
@lru_cache()
def load_model():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    tokenizer = AutoTokenizer.from_pretrained(HF_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(HF_MODEL)
    model.eval()

    # Extract id2label mapping from config
    id2label = model.config.id2label

    return tokenizer, model, id2label


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    tokenizer, model, id2label = load_model()

    # tokenize input
    enc = tokenizer(
        req.texts,
        truncation=True,
        padding=True,
        return_tensors="pt"
    )

    with torch.no_grad():
        output = model(**enc)

    # softmax
    probs = torch.nn.functional.softmax(output.logits, dim=-1).cpu().numpy()
    pred_ids = np.argmax(probs, axis=1)

    # convert ids -> labels
    pred_labels = [id2label[int(i)] for i in pred_ids]

    return {
        "pred_ids": pred_ids.tolist(),
        "pred_labels": pred_labels,
        "scores": probs.max(axis=1).tolist()
    }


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
