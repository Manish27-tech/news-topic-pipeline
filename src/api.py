"""FastAPI topic classification service."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import CLASS_NAMES, TOPIC_GROUPS, WEB_DIR
from .predict import ModelNotFoundError, load_predictor
from .schemas import BatchPredictionRequest, PredictionRequest, PredictionResponse

EXAMPLES = [
    "The new graphics card supports hardware ray tracing and a DisplayPort connection.",
    "The team scored twice in the final period to win the hockey championship.",
    "The new graphics card supports hardware ray tracing and a DisplayPort connection.",
]


def _predictor(request: Request):
    if getattr(request.app.state, "predictor", None) is None:
        try:
            request.app.state.predictor = load_predictor()
        except ModelNotFoundError as error:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(error)
            ) from error
    return request.app.state.predictor


def create_app(predictor=None) -> FastAPI:
    app = FastAPI(
        title="News Topic API",
        version=__version__,
        description="Twenty-class topic classification for 20 Newsgroups.",
    )
    app.state.predictor = predictor
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )

    @app.get("/api/health")
    def health(request: Request) -> dict:
        loaded = getattr(request.app.state, "predictor", None) is not None
        if not loaded:
            try:
                request.app.state.predictor = load_predictor()
                loaded = True
            except ModelNotFoundError:
                loaded = False
        return {
            "status": "ok",
            "service": "news-topic-pipeline",
            "version": __version__,
            "model_loaded": loaded,
        }

    @app.get("/api/classes")
    def classes() -> dict:
        return {
            "classes": [
                {"label": label, "name": name, "topic_group": TOPIC_GROUPS.get(name, "Other")}
                for label, name in CLASS_NAMES.items()
            ]
        }

    @app.get("/api/examples")
    def examples() -> dict:
        return {"examples": EXAMPLES}

    @app.get("/api/model")
    def model_info(request: Request) -> dict:
        return _predictor(request).info()

    @app.post("/api/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest, request: Request) -> dict:
        try:
            return _predictor(request).predict([payload.text], payload.top_k)[0]
        except ValueError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)
            ) from error

    @app.post("/api/predict/batch", response_model=list[PredictionResponse])
    def predict_batch(payload: BatchPredictionRequest, request: Request) -> list[dict]:
        try:
            return _predictor(request).predict(payload.texts, payload.top_k)
        except ValueError as error:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(error)
            ) from error

    if WEB_DIR.exists():
        app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
    return app


app = create_app()
