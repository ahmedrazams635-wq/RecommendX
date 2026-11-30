from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def sample_movies() -> pd.DataFrame:
    """A small, hand-built movie catalog with deliberate genre overlap."""
    return pd.DataFrame(
        [
            {"movie_id": 1, "title": "Action One (2001)", "genres": "Action|Thriller"},
            {"movie_id": 2, "title": "Action Two (2002)", "genres": "Action|Thriller"},
            {"movie_id": 3, "title": "Rom Com One (2003)", "genres": "Romance|Comedy"},
            {"movie_id": 4, "title": "Rom Com Two (2004)", "genres": "Romance|Comedy"},
            {"movie_id": 5, "title": "Documentary One (2005)", "genres": "Documentary"},
            {"movie_id": 6, "title": "Horror One (2006)", "genres": "Horror"},
        ]
    )


@pytest.fixture
def sample_ratings() -> pd.DataFrame:
    """Hand-built ratings with a clear structure: user 1 and user 2 share taste
    (both like action, dislike rom-coms); user 3 is a lone rom-com fan.
    """
    rows = [
        # user 1: loves action, dislikes rom-com
        {"user_id": 1, "movie_id": 1, "rating": 5, "timestamp": 1},
        {"user_id": 1, "movie_id": 2, "rating": 5, "timestamp": 2},
        {"user_id": 1, "movie_id": 3, "rating": 1, "timestamp": 3},
        {"user_id": 1, "movie_id": 5, "rating": 3, "timestamp": 4},
        # user 2: shares user 1's taste almost exactly
        {"user_id": 2, "movie_id": 1, "rating": 4, "timestamp": 5},
        {"user_id": 2, "movie_id": 3, "rating": 2, "timestamp": 6},
        {"user_id": 2, "movie_id": 4, "rating": 1, "timestamp": 7},
        {"user_id": 2, "movie_id": 6, "rating": 3, "timestamp": 8},
        # user 3: loves rom-com, the opposite taste from user 1/2
        {"user_id": 3, "movie_id": 3, "rating": 5, "timestamp": 9},
        {"user_id": 3, "movie_id": 4, "rating": 5, "timestamp": 10},
        {"user_id": 3, "movie_id": 1, "rating": 2, "timestamp": 11},
        {"user_id": 3, "movie_id": 5, "rating": 3, "timestamp": 12},
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def tmp_movies_csv(tmp_path, sample_movies):
    path = tmp_path / "movies.csv"
    sample_movies.to_csv(path, index=False)
    return path


@pytest.fixture
def tmp_ratings_csv(tmp_path, sample_ratings):
    path = tmp_path / "ratings.csv"
    sample_ratings.to_csv(path, index=False)
    return path
