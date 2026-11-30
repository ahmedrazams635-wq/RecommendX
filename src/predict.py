"""Inference layer: load the saved hybrid recommender and serve predictions.

This is the thin layer the FastAPI app (and tests) call -- it owns the
on-disk artifact format and the user/movie-facing error types, so the API
layer itself stays focused on HTTP concerns.
"""

from __future__ import annotations

from pathlib import Path

import joblib

from config import MODEL_PATH, MOVIE_ID_COL, TOP_K, USER_ID_COL
from src.hybrid import HybridRecommender


class ModelNotFoundError(FileNotFoundError):
    """Raised when the trained model artifact has not been built yet."""


class UserNotFoundError(KeyError):
    """Raised when a user_id has no ratings in the dataset."""


class MovieNotFoundError(KeyError):
    """Raised when a movie_id does not exist in the dataset."""


def load_model_artifact(path: str | Path = MODEL_PATH) -> dict:
    path = Path(path)
    if not path.exists():
        raise ModelNotFoundError(
            f"No trained model found at {path}. Run `python train.py` first."
        )
    return joblib.load(path)


def recommend_for_user(artifact: dict, user_id: int, top_k: int = TOP_K) -> dict:
    """Return hybrid recommendations for a known user, excluding already-rated movies."""
    ratings = artifact["ratings"]
    hybrid: HybridRecommender = artifact["hybrid"]

    if user_id not in set(ratings[USER_ID_COL]):
        raise UserNotFoundError(f"user_id {user_id} has no ratings in the dataset.")

    recommendations = hybrid.recommend(user_id, ratings, top_k=top_k)
    n_ratings = int((ratings[USER_ID_COL] == user_id).sum())
    return {
        "user_id": user_id,
        "n_ratings": n_ratings,
        "cf_weight": artifact.get("cf_weight"),
        "content_weight": artifact.get("content_weight"),
        "recommendations": [r.to_dict() for r in recommendations],
    }


def similar_movies_for(artifact: dict, movie_id: int, top_n: int = 10) -> dict:
    """Return the top_n movies most similar to the given movie by genre content."""
    movies = artifact["movies"]
    hybrid: HybridRecommender = artifact["hybrid"]

    if movie_id not in set(movies[MOVIE_ID_COL]):
        raise MovieNotFoundError(f"movie_id {movie_id} does not exist.")

    pairs = hybrid.content_model.similar_movies(movie_id, top_n=top_n)
    movies_indexed = movies.set_index(MOVIE_ID_COL)
    source_title = str(movies_indexed.loc[movie_id, "title"])

    similar = [
        {
            "movie_id": mid,
            "title": str(movies_indexed.loc[mid, "title"]),
            "genres": str(movies_indexed.loc[mid, "genres"]),
            "similarity": round(score, 4),
        }
        for mid, score in pairs
    ]
    return {"movie_id": movie_id, "title": source_title, "similar_movies": similar}
