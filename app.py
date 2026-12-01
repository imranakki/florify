"""Florify REST API. Business logic lives in src/; this file only validates and routes.

Run locally:
    uvicorn app:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs
"""

import json
import os
import time
from contextlib import asynccontextmanager
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.data_collection import GOEMOTIONS_LABELS
from src.intent import extract_intent
from src.pipeline import MODEL_VERSION, generate_bouquet, load_artifacts, predict_emotions
from src.recommender import embed, explain, recommend_flowers

MAX_TEXT_LENGTH = int(os.getenv("FLORIFY_MAX_TEXT_LENGTH", "1000"))
DEVICE = os.getenv("FLORIFY_DEVICE") or None
MODEL_OVERRIDE = os.getenv("FLORIFY_MODEL") or None

OCCASIONS = Literal["sympathy", "get_well", "apology", "reconciliation", "birthday", "anniversary", "wedding",
                    "romance", "congratulations", "thank_you", "celebration"]
RELATIONSHIPS = Literal["romantic", "family", "friend", "professional"]
STATE = {}


@asynccontextmanager
async def lifespan(app):
    STATE.update(load_artifacts(device=DEVICE, model_name=MODEL_OVERRIDE))
    yield
    STATE.clear()


app = FastAPI(
    title="Florify API",
    version=MODEL_VERSION,
    description="Turns the emotions in a message into a bouquet grounded in documented flower symbolism.",
    lifespan=lifespan,
)


class TextRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH, examples=["Thank you for everything you did for me."])

    @field_validator("text")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("text must contain non-whitespace characters")
        return value.strip()


class RecommendRequest(TextRequest):
    occasion: Optional[OCCASIONS] = None
    relationship: Optional[RELATIONSHIPS] = None
    romantic_intensity: Optional[Literal["low", "medium", "high"]] = None
    preferred_colors: list[str] = Field(default_factory=list, max_length=10)
    excluded_flowers: list[str] = Field(default_factory=list, max_length=50)
    method: Literal["hybrid", "emotion", "semantic", "occasion", "euclidean"] = "hybrid"
    top_k: int = Field(10, ge=1, le=50)


class BouquetRequest(TextRequest):
    occasion: Optional[OCCASIONS] = None
    relationship: Optional[RELATIONSHIPS] = None
    romantic_intensity: Optional[Literal["low", "medium", "high"]] = None
    budget: Optional[float] = Field(None, gt=0, le=10_000)
    currency: str = Field("CAD", pattern=r"^[A-Z]{3}$")
    total_stems: int = Field(12, ge=1, le=100)
    preferred_colors: list[str] = Field(default_factory=list, max_length=10)
    excluded_flowers: list[str] = Field(default_factory=list, max_length=50)
    solver: Literal["cpsat", "greedy"] = "cpsat"
    method: Literal["hybrid", "emotion", "semantic", "occasion", "euclidean"] = "hybrid"
    max_colors: Optional[int] = Field(None, ge=1, le=10)
    min_flowers: Optional[int] = Field(None, ge=1, le=20)
    max_per_flower: Optional[int] = Field(None, ge=1, le=100)


def elapsed_ms(start):
    return round(1000 * (time.perf_counter() - start), 1)


@app.get("/health")
def health():
    ready = bool(STATE)
    return {
        "status": "ok" if ready else "loading",
        "model_loaded": ready,
        "emotion_model": STATE.get("model_name"),
        "device": DEVICE or "auto",
        "startup_seconds": round(STATE.get("startup_seconds", 0.0), 2),
    }


@app.post("/v1/emotions")
def emotions(request: TextRequest):
    start = time.perf_counter()
    probabilities, detected = predict_emotions(request.text, STATE)
    return {
        "model_version": MODEL_VERSION,
        "emotions": {label: round(float(p), 4) for label, p in zip(GOEMOTIONS_LABELS, probabilities)},
        "detected_emotions": detected,
        "thresholds": dict(zip(GOEMOTIONS_LABELS, STATE["thresholds"].round(2).tolist())),
        "processing_time_ms": elapsed_ms(start),
    }


@app.post("/v1/flowers/recommend")
def recommend(request: RecommendRequest):
    start = time.perf_counter()
    probabilities, detected = predict_emotions(request.text, STATE)
    intent, target = extract_intent(request.text, probabilities, request.occasion, request.relationship,
                                    request.romantic_intensity)
    ranked = recommend_flowers(
        target, STATE["flowers"], STATE["reps"], intent, embed(STATE["encoder"], [request.text])[0],
        method=request.method, vectors=STATE["manifest"]["flower_representation"]["vectors"],
        preferred_colors=request.preferred_colors, excluded_flowers=request.excluded_flowers, top_k=request.top_k,
    )
    if ranked.empty:
        raise HTTPException(422, "No flower is left after the exclusions.")
    flowers = []
    for _, row in ranked.iterrows():
        explanation, meanings = explain(row, target, STATE["phrases"])
        flowers.append({
            "flower_id": int(row["flower_id"]), "name": row["name"], "color": row["color"],
            "score": round(float(row["score"]), 4),
            "emotion_score": round(float(row["emotion_score"]), 4),
            "semantic_score": round(float(row["semantic_score"]), 4),
            "occasion_score": round(float(row["occasion_score"]), 4),
            "meanings": meanings, "explanation": explanation, "sources": row["sources"].split("|"),
            "why_ranked": why_ranked(row),
        })
    return {
        "model_version": MODEL_VERSION,
        "detected_emotions": detected,
        "intent": intent["summary"],
        "context": intent,
        "flowers": flowers,
        "processing_time_ms": elapsed_ms(start),
    }


def why_ranked(row):
    """One sentence naming the score parts behind a flower's rank."""
    parts = [f"emotion match {row['emotion_score']:.2f}", f"meaning similarity to your message {row['semantic_score']:.2f}"]
    if row["occasion_score"] > 0:
        parts.append("fits the occasion")
    return "Ranked by " + ", ".join(parts) + "."


@app.post("/v1/bouquets/generate")
def generate(request: BouquetRequest):
    overrides = {}
    for key in ["max_colors", "min_flowers", "max_per_flower"]:
        value = getattr(request, key)
        if value is not None:
            overrides[key] = value
    result = generate_bouquet(
        request.text, STATE, occasion=request.occasion, relationship=request.relationship,
        budget=request.budget, currency=request.currency, total_stems=request.total_stems,
        preferred_colors=request.preferred_colors, excluded_flowers=request.excluded_flowers,
        romantic_intensity=request.romantic_intensity, method=request.method, solver=request.solver,
        constraint_overrides=overrides,
    )
    if not result["bouquet"]["feasible"]:
        # 422: the request is valid JSON but no bouquet satisfies its constraints.
        return JSONResponse(status_code=422, content={"detail": "No bouquet satisfies the constraints.", **result})
    return result


def flower_record(row):
    # A JSON round trip turns numpy scalars into plain Python values and NaN into null.
    record = json.loads(row.to_json())
    record["meanings"] = record.pop("meaning").split("; ")
    record.pop("meaning_sources", None)
    return record


@app.get("/v1/flowers")
def list_flowers(name: Optional[str] = Query(None, max_length=50), color: Optional[str] = Query(None, max_length=30),
                 occasion: Optional[str] = Query(None, max_length=30)):
    table = STATE["flowers"]
    if name:
        table = table[table["name"].str.lower() == name.lower()]
    if color:
        table = table[table["color"].str.lower() == color.lower()]
    if occasion:
        table = table[table["occasion"].fillna("").str.split("|").apply(lambda tags: occasion in tags)]
    return {"count": len(table), "flowers": [flower_record(row) for _, row in table.iterrows()]}


@app.get("/v1/flowers/{flower_id}")
def get_flower(flower_id: int):
    table = STATE["flowers"]
    match = table[table["flower_id"] == flower_id]
    if match.empty:
        raise HTTPException(404, f"Flower {flower_id} not found.")
    return flower_record(match.iloc[0])


@app.get("/v1/model/info")
def model_info():
    manifest = STATE["manifest"]
    return {
        "model_version": manifest["model_version"],
        "emotion_model": manifest["emotion_model"],
        "active_emotion_model": STATE["model_name"],
        "labels": manifest["labels"],
        "thresholds": manifest["thresholds"],
        "training_metrics": manifest["training_metrics"],
        "dataset_version": manifest["dataset_version"],
        "flower_representation": manifest["flower_representation"],
        "prices": manifest["prices"],
    }
