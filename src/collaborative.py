"""User-based collaborative filtering.

Builds a user-item rating matrix, computes user-user cosine similarity on
mean-centered ratings (so that a user who rates everything high and one who
rates everything low but with the same *relative* preferences are still
considered similar), and predicts a user's rating for an unrated movie as a
similarity-weighted average of their nearest neighbors' (mean-centered)
ratings.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from config import CF_NEIGHBORS, MOVIE_ID_COL, RATING_COL, USER_ID_COL


class CollaborativeFilteringModel:
    """User-based collaborative filtering over an explicit user-item matrix."""

    def __init__(self, n_neighbors: int = CF_NEIGHBORS) -> None:
        self.n_neighbors = n_neighbors
        self.user_ids: np.ndarray | None = None
        self.movie_ids: np.ndarray | None = None
        self._user_index: dict[int, int] = {}
        self._movie_index: dict[int, int] = {}
        self.rating_matrix: np.ndarray | None = None  # users x movies, 0 = unrated
        self.user_means: np.ndarray | None = None
        self.similarity: np.ndarray | None = None  # user x user cosine similarity

    def fit(self, ratings: pd.DataFrame) -> CollaborativeFilteringModel:
        self.user_ids = np.sort(ratings[USER_ID_COL].unique())
        self.movie_ids = np.sort(ratings[MOVIE_ID_COL].unique())
        self._user_index = {uid: i for i, uid in enumerate(self.user_ids)}
        self._movie_index = {mid: i for i, mid in enumerate(self.movie_ids)}

        matrix = np.zeros((len(self.user_ids), len(self.movie_ids)), dtype=np.float32)
        rows = ratings[USER_ID_COL].map(self._user_index).to_numpy()
        cols = ratings[MOVIE_ID_COL].map(self._movie_index).to_numpy()
        matrix[rows, cols] = ratings[RATING_COL].to_numpy()
        self.rating_matrix = matrix

        # Mean-center each user's ratings over the movies they actually rated
        # (not over all movies, since unrated entries are 0 and would skew
        # the mean toward zero otherwise).
        mask = matrix > 0
        counts = mask.sum(axis=1)
        counts_safe = np.where(counts == 0, 1, counts)
        means = matrix.sum(axis=1) / counts_safe
        self.user_means = means

        centered = np.where(mask, matrix - means[:, None], 0.0)
        self.similarity = cosine_similarity(centered)
        np.fill_diagonal(self.similarity, 0.0)  # a user is never their own neighbor
        return self

    def n_ratings_for_user(self, user_id: int) -> int:
        if user_id not in self._user_index:
            return 0
        row = self.rating_matrix[self._user_index[user_id]]
        return int((row > 0).sum())

    def rated_movie_ids(self, user_id: int) -> set[int]:
        if user_id not in self._user_index:
            return set()
        row = self.rating_matrix[self._user_index[user_id]]
        rated_positions = np.nonzero(row > 0)[0]
        return {int(self.movie_ids[p]) for p in rated_positions}

    def predict_scores(self, user_id: int) -> dict[int, float]:
        """Predict a CF score for every movie the given user has not rated.

        Returns a dict of {movie_id: predicted_rating}. Empty if the user is
        unknown or has no similar neighbors with relevant ratings.
        """
        if user_id not in self._user_index:
            return {}

        u = self._user_index[user_id]
        sims = self.similarity[u]
        top_neighbors = np.argsort(sims)[::-1][: self.n_neighbors]
        top_neighbors = top_neighbors[sims[top_neighbors] > 0]
        if len(top_neighbors) == 0:
            return {}

        neighbor_sims = sims[top_neighbors]
        neighbor_ratings = self.rating_matrix[top_neighbors]  # (k, n_movies)
        neighbor_means = self.user_means[top_neighbors]

        rated_mask = neighbor_ratings > 0
        centered = np.where(rated_mask, neighbor_ratings - neighbor_means[:, None], 0.0)

        weighted_sum = neighbor_sims @ centered  # (n_movies,)
        weight_total = neighbor_sims @ rated_mask  # (n_movies,) -- sum of |sim| for raters

        user_row = self.rating_matrix[u]
        unrated = user_row == 0
        has_signal = weight_total > 1e-9

        predicted = np.full(len(self.movie_ids), np.nan)
        valid = unrated & has_signal
        predicted[valid] = self.user_means[u] + weighted_sum[valid] / weight_total[valid]

        scores = {
            int(self.movie_ids[i]): float(np.clip(predicted[i], 1.0, 5.0))
            for i in np.nonzero(valid)[0]
        }
        return scores

    def similar_users(self, user_id: int, top_n: int = 5) -> list[tuple[int, float]]:
        """Return the top_n most similar users and their similarity score."""
        if user_id not in self._user_index:
            return []
        u = self._user_index[user_id]
        sims = self.similarity[u]
        top = np.argsort(sims)[::-1][:top_n]
        return [(int(self.user_ids[i]), float(sims[i])) for i in top if sims[i] > 0]
