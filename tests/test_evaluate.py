from __future__ import annotations

import pandas as pd

from src.evaluate import (
    evaluate_recommender,
    precision_recall_at_k,
    train_test_split_ratings,
)


def test_precision_recall_perfect_match():
    p, r = precision_recall_at_k([1, 2, 3], {1, 2, 3}, k=3)
    assert p == 1.0
    assert r == 1.0


def test_precision_recall_no_overlap():
    p, r = precision_recall_at_k([1, 2, 3], {4, 5}, k=3)
    assert p == 0.0
    assert r == 0.0


def test_precision_recall_partial_overlap():
    p, r = precision_recall_at_k([1, 2, 3, 4], {1, 99}, k=4)
    assert p == 0.25  # 1 hit out of 4 recommended
    assert r == 0.5  # 1 hit out of 2 relevant


def test_precision_recall_empty_relevant_set():
    p, r = precision_recall_at_k([1, 2, 3], set(), k=3)
    assert p == 0.0
    assert r == 0.0


def test_precision_recall_respects_k_truncation():
    # Only the top-2 of the recommended list should count for k=2.
    p, _ = precision_recall_at_k([1, 2, 3], {3}, k=2)
    assert p == 0.0  # the hit (3) is outside the top-2 window


def _ratings_with_enough_history() -> pd.DataFrame:
    """Two users each with 15 distinct-movie ratings, enough to clear the
    evaluation module's MIN_RATINGS_TO_EVALUATE (10) threshold.
    """
    rows = []
    for user_id in (1, 2):
        for movie_id in range(1, 16):
            rows.append(
                {
                    "user_id": user_id,
                    "movie_id": movie_id + (100 if user_id == 2 else 0),
                    "rating": 3,
                    "timestamp": movie_id,
                }
            )
    return pd.DataFrame(rows)


def test_train_test_split_ratings_covers_all_rows():
    big = _ratings_with_enough_history()
    train, test = train_test_split_ratings(big, test_fraction=0.2, seed=0)
    assert len(train) + len(test) == len(big)
    assert len(test) > 0


def test_train_test_split_no_row_appears_in_both():
    big = _ratings_with_enough_history()
    train, test = train_test_split_ratings(big, test_fraction=0.2, seed=0)
    train_pairs = set(zip(train["user_id"], train["movie_id"], strict=True))
    test_pairs = set(zip(test["user_id"], test["movie_id"], strict=True))
    assert train_pairs.isdisjoint(test_pairs)


def test_evaluate_recommender_perfect_recommender_scores_one():
    test_ratings = pd.DataFrame(
        [
            {"user_id": 1, "movie_id": 10, "rating": 5},
            {"user_id": 1, "movie_id": 11, "rating": 4},
        ]
    )

    def perfect_recommend(user_id, k):
        return [10, 11][:k]

    metrics = evaluate_recommender(perfect_recommend, test_ratings, [1], k_values=[2])
    assert metrics["precision"][2] == 1.0
    assert metrics["recall"][2] == 1.0


def test_evaluate_recommender_skips_users_with_no_relevant_items():
    test_ratings = pd.DataFrame([{"user_id": 1, "movie_id": 10, "rating": 2}])  # below threshold

    def recommend(user_id, k):
        return [10]

    metrics = evaluate_recommender(recommend, test_ratings, [1], k_values=[5])
    assert metrics["precision"][5] == 0.0
    assert metrics["recall"][5] == 0.0


def test_evaluate_recommender_counts_only_users_actually_scored():
    test_ratings = pd.DataFrame(
        [
            {"user_id": 1, "movie_id": 10, "rating": 5},
            {"user_id": 2, "movie_id": 20, "rating": 2},  # below threshold: skipped
        ]
    )

    metrics = evaluate_recommender(
        lambda user_id, k: [10], test_ratings, [1, 2, 3], k_values=[1]
    )
    assert metrics["n_users_evaluated"] == 1
