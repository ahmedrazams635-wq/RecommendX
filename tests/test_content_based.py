from __future__ import annotations

import numpy as np

from src.content_based import ContentBasedModel


def test_fit_builds_similarity_matrix(sample_movies):
    model = ContentBasedModel().fit(sample_movies)
    assert model.similarity.shape == (6, 6)


def test_identical_genre_movies_are_most_similar(sample_movies):
    """Movies 1 and 2 share the exact same genres (Action|Thriller)."""
    model = ContentBasedModel().fit(sample_movies)
    similar = model.similar_movies(1, top_n=5)
    top_id, top_score = similar[0]
    assert top_id == 2
    assert top_score > 0.99


def test_similar_movies_excludes_self(sample_movies):
    model = ContentBasedModel().fit(sample_movies)
    similar_ids = [mid for mid, _ in model.similar_movies(1, top_n=10)]
    assert 1 not in similar_ids


def test_unknown_movie_returns_empty(sample_movies):
    model = ContentBasedModel().fit(sample_movies)
    assert model.similar_movies(999) == []


def test_user_profile_reflects_liked_genres(sample_movies, sample_ratings):
    """User 1 loves action (rated 5) and dislikes rom-com (rated 1); their
    profile should score action movies higher than rom-com movies.
    """
    model = ContentBasedModel().fit(sample_movies)
    user_1_ratings = sample_ratings[sample_ratings["user_id"] == 1]
    profile = model.user_profile(user_1_ratings)
    assert profile is not None

    scores = model.score_all_movies(profile)
    action_score = scores[2]  # Action|Thriller, unrated by user 1
    romcom_score = scores[4]  # Romance|Comedy, unrated by user 1
    assert action_score > romcom_score


def test_user_profile_empty_ratings_returns_none(sample_movies):
    model = ContentBasedModel().fit(sample_movies)
    empty = sample_movies.iloc[0:0][["movie_id"]].assign(rating=[])
    assert model.user_profile(empty) is None


def test_score_all_movies_handles_zero_vector(sample_movies):
    model = ContentBasedModel().fit(sample_movies)
    assert model.score_all_movies(np.zeros(5)) == {}
