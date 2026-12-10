"""FastAPI backend. Run: uvicorn api:app --reload  (docs at /docs)"""
import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel
import config as C
from genai.agent import ask, report
from src.predict import forecast
from src.satellite import analyse

app = FastAPI(title="Monsoon Weather Intelligence API")


class Query(BaseModel):
    question: str
    history: list = []


def _guard(fn, *a):
    try:
        return fn(*a)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError:
        raise HTTPException(503, "Data or model missing. Run python -m src.data and python -m src.train")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/cities")
def cities():
    return C.CITIES


@app.get("/forecast/{city}")
def get_forecast(city: str, date: str | None = None):
    return _guard(forecast, city, date)


@app.get("/report/{city}")
def get_report(city: str):
    return {"markdown": _guard(report, city)}


@app.post("/ask")
def post_ask(q: Query):
    history = [m for m in q.history if isinstance(m, dict) and m.get("role") in ("user", "assistant")
               and isinstance(m.get("content"), str)]
    return _guard(ask, q.question, history)


@app.post("/satellite")
async def satellite(file: UploadFile = File(...)):
    data = await file.read(10_000_001)
    if len(data) > 10_000_000:
        raise HTTPException(413, "Image too large")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if img is None:
        raise HTTPException(400, "Not an image")
    return analyse(img)
