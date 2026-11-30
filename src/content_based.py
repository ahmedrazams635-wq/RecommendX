"""Content-based filtering using TF-IDF over movie genres.

Each movie's genre list (e.g. "Action|Sci-Fi|Thriller") is treated as a
small document ("Action Sci-Fi Thriller"); TF-IDF turns that into a vector
space where movies sharing rarer genre combinations are pulled closer
together than movies sharing only common ones. A user's "taste profile" is
the rating-weighted average of the TF-IDF vectors of the movies they rated,
so movies similar to what they rated highly score higher.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import MOVIE_ID_COL, RATING_COL


class ContentBasedModel:
    """TF-IDF genre similarity-based content recommender."""

    def __init__(self) -> None:
        self.movie_ids: np.ndarray | None = None
        self._movie_index: dict[int, int] = {}
        self.tfidf_matrix = None  # sparse (n_movies, n_terms)
        self.similarity: np.ndarray | None = None  # movie x movie cosine similarity
        self.vectorizer: TfidfVectorizer | None = None

    def fit(self, movies: pd.DataFrame) -> ContentBasedModel:
        self.movie_ids = movies[MOVIE_ID_COL].to_numpy()
        self._movie_index = {mid: i for i, mid in enumerate(self.movie_ids)}

        # Genres are pipe-separated (e.g. "Action|Sci-Fi"); turn each into a
        # space-separated "document" so TF-IDF treats each genre as a token.
        docs = movies["genres"].str.replace("|", " ", regex=False)
        self.vectorizer = TfidfVectorizer(token_pattern=r"[^\s]+")
        self.tfidf_matrix = self.vectorizer.fit_transform(docs)
        self.similarity = cosine_similarity(self.tfidf_matrix)
        return self

    def similar_movies(self, movie_id: int, top_n: int = 10) -> list[tuple[int, float]]:
        """Return the top_n movies most similar to the given movie (by genre)."""
        if movie_id not in self._movie_index:
            return []
        idx = self._movie_index[movie_id]
        sims = self.similarity[idx].copy()
        sims[idx] = -1.0  # never recommend the movie to itself
        top = np.argsort(sims)[::-1][:top_n]
        return [(int(self.movie_ids[i]), float(sims[i])) for i in top if sims[i] > 0]

    def user_profile(self, user_ratings: pd.DataFrame) -> np.ndarray | None:
        """Build a user's taste profile as a rating-weighted average of TF-IDF vectors.

        `user_ratings` must contain movie_id and rating columns for a single
        user. Ratings are centered around 3.0 so that low ratings subtract
        from the profile (expressing dislike) rather than just contributing
        less.
        """
        if user_ratings.empty:
            return None
        indices = [
            self._movie_index[mid]
            for mid in user_ratings[MOVIE_ID_COL]
            if mid in self._movie_index
        ]
        if not indices:
            return None
        weights = (user_ratings[RATING_COL].to_numpy() - 3.0).reshape(-1, 1)
        vectors = self.tfidf_matrix[indices].toarray()
        profile = (weights * vectors).sum(axis=0)
        norm = np.linalg.norm(profile)
        if norm > 0:
            profile = profile / norm
        return profile

    def score_all_movies(self, profile: np.ndarray) -> dict[int, float]:
        """Score every movie's cosine similarity to a user profile vector, in [-1, 1]."""
        if profile is None or np.all(profile == 0):
            return {}
        sims = cosine_similarity(self.tfidf_matrix, profile.reshape(1, -1)).ravel()
        return {int(self.movie_ids[i]): float(sims[i]) for i in range(len(self.movie_ids))}
