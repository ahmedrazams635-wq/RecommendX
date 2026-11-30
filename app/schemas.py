"""Pydantic request/response schemas for the RecommendX API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from config import TOP_K


class RecommendationItem(BaseModel):
    movie_id: int
    title: str
    genres: str
    score: float
    cf_score: float | None = None
    content_score: float | None = None
    explanation: str


class RecommendationResponse(BaseModel):
    user_id: int
    n_ratings: int
    cf_weight: float | None = None
    content_weight: float | None = None
    recommendations: list[RecommendationItem]

    model_config = {
        "json_schema_extra": {
            "example": {
                "user_id": 1,
                "n_ratings": 38,
                "cf_weight": 0.2,
                "content_weight": 0.8,
                "recommendations": [
                    {
                        "movie_id": 487,
                        "title": "Wild Horizon (1987)",
                        "genres": "Documentary|Horror",
                        "score": 0.78,
                        "cf_score": 4.19,
                        "content_score": 0.78,
                        "explanation": (
                            "Recommended because similar users rated it highly, and it "
                            "shares genres (Documentary, Horror) with movies you rated well."
                        ),
                    }
                ],
            }
        }
    }


class SimilarMovieItem(BaseModel):
    movie_id: int
    title: str
    genres: str
    similarity: float


class SimilarMoviesResponse(BaseModel):
    movie_id: int
    title: str
    similar_movies: list[SimilarMovieItem]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    selected_model: str | None = None
    n_users: int | None = None
    n_movies: int | None = None


class ModelInfoResponse(BaseModel):
    selected_model_name: str
    cf_weight: float
    content_weight: float
    n_users: int
    n_movies: int
    n_ratings: int
    n_train_ratings: int
    n_test_ratings: int
    default_top_k: int
    eval_k_values: list[int]


class RecommendQueryParams(BaseModel):
    top_k: int = Field(TOP_K, ge=1, le=50, description="Number of recommendations to return")
