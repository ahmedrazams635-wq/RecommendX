"""RecommendX FastAPI application.

Run with: uvicorn app.main:app --reload
Docs available at /docs once running.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.schemas import (
    HealthResponse,
    ModelInfoResponse,
    RecommendationResponse,
    SimilarMoviesResponse,
)
from config import METADATA_PATH, TOP_K
from src.predict import (
    ModelNotFoundError,
    MovieNotFoundError,
    UserNotFoundError,
    load_model_artifact,
    recommend_for_user,
    similar_movies_for,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("recommendx.api")

app = FastAPI(
    title="RecommendX",
    description="Hybrid (collaborative + content-based) movie recommendation API.",
    version="1.0.0",
)

_state: dict[str, object | None] = {"artifact": None, "metadata": None}


@app.on_event("startup")
def startup_load_model() -> None:
    """Load the saved model artifact once at startup."""
    try:
        _state["artifact"] = load_model_artifact()
        if METADATA_PATH.exists():
            with open(METADATA_PATH) as f:
                _state["metadata"] = json.load(f)
        logger.info("Model loaded: %s", _state["artifact"]["selected_model_name"])
    except ModelNotFoundError as exc:
        _state["artifact"] = None
        logger.warning("Model not available at startup: %s", exc)


def _require_artifact() -> dict:
    artifact = _state.get("artifact")
    if artifact is None:
        raise HTTPException(
            status_code=503,
            detail="Model is not available. Run `python train.py` first.",
        )
    return artifact


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    artifact = _state.get("artifact")
    movies = artifact["movies"] if artifact else None
    ratings = artifact["ratings"] if artifact else None
    return HealthResponse(
        status="ok",
        model_loaded=artifact is not None,
        selected_model=artifact["selected_model_name"] if artifact else None,
        n_users=int(ratings["user_id"].nunique()) if ratings is not None else None,
        n_movies=int(movies["movie_id"].nunique()) if movies is not None else None,
    )


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    _require_artifact()
    meta = _state.get("metadata")
    if not meta:
        raise HTTPException(status_code=503, detail="Model metadata not available.")
    return ModelInfoResponse(**meta)


@app.get("/recommend/{user_id}", response_model=RecommendationResponse)
def recommend(
    user_id: int, top_k: int = Query(TOP_K, ge=1, le=50)
) -> RecommendationResponse:
    artifact = _require_artifact()
    try:
        result = recommend_for_user(artifact, user_id, top_k=top_k)
    except UserNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Recommendation failed")
        raise HTTPException(status_code=400, detail=f"Recommendation failed: {exc}") from exc
    return RecommendationResponse(**result)


@app.get("/similar/{movie_id}", response_model=SimilarMoviesResponse)
def similar(
    movie_id: int, top_n: int = Query(10, ge=1, le=50)
) -> SimilarMoviesResponse:
    artifact = _require_artifact()
    try:
        result = similar_movies_for(artifact, movie_id, top_n=top_n)
    except MovieNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Similar-movies lookup failed")
        raise HTTPException(status_code=400, detail=f"Similar-movies lookup failed: {exc}") from exc
    return SimilarMoviesResponse(**result)
