"""Train/test split and ranking-quality evaluation (precision@k, recall@k).

Because recommendation is a ranking problem rather than a regression
problem, "accuracy" is measured as: for each user, hide a fraction of their
(high) ratings, generate top-k recommendations from everything else they
rated, and check how many of the hidden "relevant" movies made the top-k
list.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from config import MOVIE_ID_COL, RANDOM_SEED, RATING_COL, TEST_HOLDOUT_FRACTION, USER_ID_COL

RELEVANCE_THRESHOLD = 4.0  # a held-out rating >= this is counted as "relevant"
MIN_RATINGS_TO_EVALUATE = 10  # users with fewer ratings than this are skipped for evaluation


def train_test_split_ratings(
    ratings: pd.DataFrame,
    test_fraction: float = TEST_HOLDOUT_FRACTION,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split each user's ratings into train/test, preserving per-user coverage.

    A per-user (rather than global random) split ensures every user who has
    enough ratings still appears in both train and test, which a naive
    global random split would not guarantee for lightly-active users.
    """
    rng = np.random.default_rng(seed)
    train_parts, test_parts = [], []
    for _, group in ratings.groupby(USER_ID_COL):
        n = len(group)
        if n < MIN_RATINGS_TO_EVALUATE:
            train_parts.append(group)
            continue
        n_test = max(1, round(n * test_fraction))
        shuffled = group.sample(frac=1.0, random_state=rng.integers(0, 2**31 - 1))
        test_parts.append(shuffled.iloc[:n_test])
        train_parts.append(shuffled.iloc[n_test:])

    train_df = pd.concat(train_parts).sort_values([USER_ID_COL]).reset_index(drop=True)
    test_df = (
        pd.concat(test_parts).sort_values([USER_ID_COL]).reset_index(drop=True)
        if test_parts
        else pd.DataFrame(columns=ratings.columns)
    )
    return train_df, test_df


def precision_recall_at_k(
    recommended_ids: list[int], relevant_ids: set[int], k: int
) -> tuple[float, float]:
    """Precision@k and recall@k for one user's recommendation list."""
    top_k = recommended_ids[:k]
    if not top_k or not relevant_ids:
        return 0.0, 0.0
    n_hits = len(set(top_k) & relevant_ids)
    precision = n_hits / len(top_k)
    recall = n_hits / len(relevant_ids)
    return precision, recall


def evaluate_recommender(
    recommend_fn,
    test_ratings: pd.DataFrame,
    user_ids: list[int],
    k_values: list[int],
) -> dict[str, dict[int, float]]:
    """Evaluate a recommender for a set of users against held-out relevant movies.

    `recommend_fn(user_id, top_k)` must return an ordered list of movie_ids.
    Returns {"precision": {k: mean_precision}, "recall": {k: mean_recall}}
    plus `n_users_evaluated`, the number of users that were actually scored
    (users with no relevant held-out movie are skipped and not counted).
    """
    max_k = max(k_values)
    precisions: dict[int, list[float]] = {k: [] for k in k_values}
    recalls: dict[int, list[float]] = {k: [] for k in k_values}
    evaluated_users: set[int] = set()

    for user_id in user_ids:
        relevant = set(
            test_ratings.loc[
                (test_ratings[USER_ID_COL] == user_id)
                & (test_ratings[RATING_COL] >= RELEVANCE_THRESHOLD),
                MOVIE_ID_COL,
            ]
        )
        if not relevant:
            continue
        evaluated_users.add(user_id)
        recommended = recommend_fn(user_id, max_k)
        for k in k_values:
            p, r = precision_recall_at_k(recommended, relevant, k)
            precisions[k].append(p)
            recalls[k].append(r)

    return {
        "precision": {k: float(np.mean(v)) if v else 0.0 for k, v in precisions.items()},
        "recall": {k: float(np.mean(v)) if v else 0.0 for k, v in recalls.items()},
        "n_users_evaluated": len(evaluated_users),
    }
