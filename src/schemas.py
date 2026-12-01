"""FastAPI request and response schemas."""

from __future__ import annotations

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)
    top_k: int = Field(default=3, ge=1, le=20)


class BatchPredictionRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=50)
    top_k: int = Field(default=3, ge=1, le=20)


class ClassProbability(BaseModel):
    label: int
    label_name: str
    topic_group: str
    probability: float


class PredictionResponse(BaseModel):
    label: int
    label_name: str
    topic_group: str
    confidence: float
    top_k: list[ClassProbability]
