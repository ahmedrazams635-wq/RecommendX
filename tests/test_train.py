from __future__ import annotations

import pandas as pd

from src.train import _popularity_ranking


def test_popularity_ranking_orders_by_high_rating_count():
    ratings = pd.DataFrame(
        [
            {"user_id": 1, "movie_id": 1, "rating": 5},
            {"user_id": 2, "movie_id": 1, "rating": 4},
            {"user_id": 3, "movie_id": 1, "rating": 5},
            {"user_id": 1, "movie_id": 2, "rating": 5},
            {"user_id": 2, "movie_id": 3, "rating": 2},  # below threshold, doesn't count
        ]
    )
    ranking = _popularity_ranking(ratings)
    assert ranking[0] == 1  # 3 high ratings
    assert 3 not in ranking  # never rated >= 4


def test_popularity_ranking_empty_when_no_high_ratings():
    ratings = pd.DataFrame([{"user_id": 1, "movie_id": 1, "rating": 2}])
    assert _popularity_ranking(ratings) == []
