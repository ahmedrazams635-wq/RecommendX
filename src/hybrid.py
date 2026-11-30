"""Hybrid recommendation: blend collaborative-filtering and content-based scores.

For a user with enough rating history, the collaborative-filtering (CF)
predicted rating (1-5 scale, rescaled to 0-1) and the content-based cosine
similarity to the user's taste profile (already roughly 0-1 for positive
preferences) are combined into a single weighted score
(`HYBRID_CF_WEIGHT`, `HYBRID_CONTENT_WEIGHT`). Movies the user has already
rated are always excluded. A user with too few ratings
(`< MIN_RATINGS_FOR_CF`) has unreliable CF neighbors, so their
recommendations fall back to content-based scoring alone -- this is the
standard cold-start handling for collaborative filtering.
"""

from __future__ import annotations

import pandas as pd

from config import (
    HYBRID_CF_WEIGHT,
    HYBRID_CONTENT_WEIGHT,
    MIN_RATINGS_FOR_CF,
    MOVIE_ID_COL,
    TOP_K,
)
from src.collaborative import CollaborativeFilteringModel
from src.content_based import ContentBasedModel


class Recommendation:
    """A single ranked recommendation with a human-readable explanation."""

    __slots__ = ("cf_score", "content_score", "explanation", "genres", "movie_id", "score", "title")

    def __init__(
        self,
        movie_id: int,
        title: str,
        genres: str,
        score: float,
        cf_score: float | None,
        content_score: float | None,
        explanation: str,
    ) -> None:
        self.movie_id = movie_id
        self.title = title
        self.genres = genres
        self.score = score
        self.cf_score = cf_score
        self.content_score = content_score
        self.explanation = explanation

    def to_dict(self) -> dict:
        return {
            "movie_id": self.movie_id,
            "title": self.title,
            "genres": self.genres,
            "score": round(self.score, 4),
            "cf_score": round(self.cf_score, 4) if self.cf_score is not None else None,
            "content_score": (
                round(self.content_score, 4) if self.content_score is not None else None
            ),
            "explanation": self.explanation,
        }


def blend_score(
    cf_raw: float | None,
    content_raw: float | None,
    cf_weight: float,
    content_weight: float,
) -> float | None:
    """Combine a raw CF predicted rating (1-5) and a raw content cosine similarity.

    CF scores are rescaled from the 1-5 rating scale to 0-1 before blending
    so neither signal dominates purely due to its native scale. Returns None
    if neither score is available (no signal at all for this movie).
    """
    cf_norm = (cf_raw - 1.0) / 4.0 if cf_raw is not None else None
    content_norm = max(content_raw, 0.0) if content_raw is not None else None
    if cf_norm is not None and content_norm is not None:
        return cf_weight * cf_norm + content_weight * content_norm
    if cf_norm is not None:
        return cf_norm
    if content_norm is not None:
        return content_norm
    return None


def _explain(cf_score: float | None, content_score: float | None, top_genre_overlap: str) -> str:
    has_cf = cf_score is not None
    has_content = content_score is not None and content_score > 0.15
    if has_cf and has_content:
        return (
            f"Recommended because similar users rated it highly, and it shares "
            f"genres ({top_genre_overlap}) with movies you rated well."
        )
    if has_cf:
        return "Recommended because users with similar taste to yours rated it highly."
    if has_content:
        return (
            f"Recommended because it shares genres ({top_genre_overlap}) "
            "with movies you rated well."
        )
    return "Recommended based on overall popularity among similar users."


class HybridRecommender:
    """Combines a fitted CollaborativeFilteringModel and ContentBasedModel."""

    def __init__(
        self,
        cf_model: CollaborativeFilteringModel,
        content_model: ContentBasedModel,
        movies: pd.DataFrame,
        cf_weight: float = HYBRID_CF_WEIGHT,
        content_weight: float = HYBRID_CONTENT_WEIGHT,
        min_ratings_for_cf: int = MIN_RATINGS_FOR_CF,
    ) -> None:
        self.cf_model = cf_model
        self.content_model = content_model
        self.movies = movies.set_index(MOVIE_ID_COL, drop=False)
        self.cf_weight = cf_weight
        self.content_weight = content_weight
        self.min_ratings_for_cf = min_ratings_for_cf

    def recommend(
        self, user_id: int, ratings: pd.DataFrame, top_k: int = TOP_K
    ) -> list[Recommendation]:
        """Return the top_k hybrid recommendations for a user, excluding already-rated movies."""
        user_ratings = ratings[ratings["user_id"] == user_id]
        rated_ids = set(user_ratings[MOVIE_ID_COL])

        n_ratings = self.cf_model.n_ratings_for_user(user_id)
        use_cf = n_ratings >= self.min_ratings_for_cf

        cf_scores: dict[int, float] = self.cf_model.predict_scores(user_id) if use_cf else {}
        profile = self.content_model.user_profile(user_ratings)
        content_scores: dict[int, float] = (
            self.content_model.score_all_movies(profile) if profile is not None else {}
        )

        candidate_ids = (set(cf_scores) | set(content_scores)) - rated_ids
        if not candidate_ids:
            # Cold start with no signal at all: fall back to nothing to rank on.
            return []

        results = []
        for mid in candidate_ids:
            cf_raw = cf_scores.get(mid)
            content_raw = content_scores.get(mid)
            blended = blend_score(cf_raw, content_raw, self.cf_weight, self.content_weight)
            if blended is None:
                continue

            movie_row = self.movies.loc[mid]
            top_genre_overlap = self._top_genre_overlap(user_ratings, movie_row["genres"])
            explanation = _explain(cf_raw, content_raw, top_genre_overlap)

            results.append(
                Recommendation(
                    movie_id=int(mid),
                    title=str(movie_row["title"]),
                    genres=str(movie_row["genres"]),
                    score=float(blended),
                    cf_score=cf_raw,
                    content_score=content_raw,
                    explanation=explanation,
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def _top_genre_overlap(self, user_ratings: pd.DataFrame, candidate_genres: str) -> str:
        """Name the genre(s) the candidate shares with the user's highly-rated movies."""
        candidate_set = set(candidate_genres.split("|"))
        liked = user_ratings[user_ratings["rating"] >= 4]
        liked_genres: set[str] = set()
        for mid in liked["movie_id"]:
            if mid in self.movies.index:
                liked_genres |= set(self.movies.loc[mid, "genres"].split("|"))
        overlap = candidate_set & liked_genres
        if overlap:
            return ", ".join(sorted(overlap))
        return ", ".join(sorted(candidate_set))
