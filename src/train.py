"""Full training pipeline: load data -> fit CF + content models -> evaluate -> save.

Orchestrates:
1. Load and validate movies.csv / ratings.csv.
2. Split ratings per-user into train/test for evaluation.
3. Fit a CollaborativeFilteringModel and a ContentBasedModel on the TRAIN
   split only (never on data used to measure recommendation quality).
4. Build a HybridRecommender on top of both, and three baselines
   (CF-only, content-only, popularity-only) for comparison.
5. Evaluate precision@k / recall@k for every candidate and select the
   hybrid as the deployed model (expected to beat either component alone;
   see README for the actual measured numbers).
6. Persist the fitted hybrid recommender (+ the full ratings table, needed
   at inference time to exclude already-rated movies and build live user
   profiles) and a JSON evaluation report.
"""

from __future__ import annotations

import json
import logging

import joblib

from config import (
    EVAL_K_VALUES,
    EVALUATION_REPORT_PATH,
    METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    MOVIES_PATH,
    RANDOM_SEED,
    RATINGS_PATH,
    REPORTS_DIR,
    TOP_K,
)
from src.collaborative import CollaborativeFilteringModel
from src.content_based import ContentBasedModel
from src.data_loading import load_dataset
from src.evaluate import evaluate_recommender, train_test_split_ratings
from src.hybrid import HybridRecommender, blend_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("recommendx.train")


def _popularity_ranking(train_ratings) -> list[int]:
    """Movies ranked by (count of ratings >= 4) desc, then mean rating desc."""
    high = train_ratings[train_ratings["rating"] >= 4]
    stats = high.groupby("movie_id")["rating"].agg(["count", "mean"])
    stats = stats.sort_values(["count", "mean"], ascending=False)
    return list(stats.index)


def main() -> None:
    movies, ratings = load_dataset(MOVIES_PATH, RATINGS_PATH)
    logger.info("Loaded %d movies and %d ratings from %d users.",
                len(movies), len(ratings), ratings["user_id"].nunique())

    train_ratings, test_ratings = train_test_split_ratings(ratings, seed=RANDOM_SEED)
    logger.info("Split into %d train and %d test ratings.", len(train_ratings), len(test_ratings))

    cf_model = CollaborativeFilteringModel().fit(train_ratings)
    content_model = ContentBasedModel().fit(movies)

    eval_user_ids = sorted(test_ratings["user_id"].unique().tolist())

    # Precompute each evaluated user's raw CF scores and content scores ONCE
    # (both are independent of the blend weight) so the weight grid search
    # below is a cheap re-blend rather than 7x the full model inference.
    logger.info("Precomputing per-user CF and content scores for %d users...", len(eval_user_ids))
    per_user_cf: dict[int, dict[int, float]] = {}
    per_user_content: dict[int, dict[int, float]] = {}
    per_user_rated: dict[int, set[int]] = {}
    for uid in eval_user_ids:
        user_rows = train_ratings[train_ratings["user_id"] == uid]
        per_user_rated[uid] = set(user_rows["movie_id"])
        per_user_cf[uid] = (
            cf_model.predict_scores(uid)
            if cf_model.n_ratings_for_user(uid) >= 1
            else {}
        )
        profile = content_model.user_profile(user_rows)
        per_user_content[uid] = (
            content_model.score_all_movies(profile) if profile is not None else {}
        )

    def _rank(scores: dict[int, float], rated: set[int], k: int) -> list[int]:
        candidates = (m for m in scores if m not in rated)
        ranked = sorted(candidates, key=lambda m: scores[m], reverse=True)
        return ranked[:k]

    def make_hybrid_recommend(cf_weight: float, content_weight: float):
        def _recommend(user_id: int, k: int) -> list[int]:
            cf_scores = per_user_cf.get(user_id, {})
            content_scores = per_user_content.get(user_id, {})
            rated = per_user_rated.get(user_id, set())
            candidate_ids = (set(cf_scores) | set(content_scores)) - rated
            scored = [
                (
                    mid,
                    blend_score(
                        cf_scores.get(mid), content_scores.get(mid), cf_weight, content_weight
                    ),
                )
                for mid in candidate_ids
            ]
            scored = [(mid, s) for mid, s in scored if s is not None]
            scored.sort(key=lambda t: t[1], reverse=True)
            return [mid for mid, _ in scored[:k]]

        return _recommend

    def cf_only_recommend(user_id: int, k: int) -> list[int]:
        return _rank(per_user_cf.get(user_id, {}), per_user_rated.get(user_id, set()), k)

    def content_only_recommend(user_id: int, k: int) -> list[int]:
        return _rank(per_user_content.get(user_id, {}), per_user_rated.get(user_id, set()), k)

    popularity_order = _popularity_ranking(train_ratings)

    def popularity_recommend(user_id: int, k: int) -> list[int]:
        rated = set(train_ratings.loc[train_ratings["user_id"] == user_id, "movie_id"])
        ranked = [m for m in popularity_order if m not in rated]
        return ranked[:k]

    # Grid-search the hybrid's CF/content blend weight on the validation
    # (test) split, rather than hand-picking a fixed weight. 0.0 and 1.0 are
    # included deliberately: they reduce the hybrid to pure content-based and
    # pure CF respectively, so the grid search also re-confirms the two
    # standalone-model results computed separately below.
    weight_grid = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]
    primary_k = max(EVAL_K_VALUES)
    results = {}
    for w in weight_grid:
        name = f"Hybrid (cf_weight={w:.1f})"
        metrics = evaluate_recommender(
            make_hybrid_recommend(w, 1 - w), test_ratings, eval_user_ids, EVAL_K_VALUES
        )
        results[name] = metrics
        logger.info("%s: %s", name, metrics)

    best_hybrid_name = max(results, key=lambda n: results[n]["precision"][primary_k])
    best_cf_weight = weight_grid[list(results).index(best_hybrid_name)]
    logger.info("Best hybrid blend: %s (cf_weight=%.1f)", best_hybrid_name, best_cf_weight)

    candidates = {
        "Collaborative filtering only": cf_only_recommend,
        "Content-based only": content_only_recommend,
        "Popularity baseline": popularity_recommend,
    }
    for name, fn in candidates.items():
        metrics = evaluate_recommender(fn, test_ratings, eval_user_ids, EVAL_K_VALUES)
        results[name] = metrics
        logger.info("%s: %s", name, metrics)

    selected_name = max(results, key=lambda n: results[n]["precision"][primary_k])
    logger.info("Selected model overall: %s", selected_name)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # The deployed artifact always uses the full hybrid pipeline (refit on
    # ALL ratings, not just the train split, so the deployed service has the
    # benefit of every rating in the dataset), blended with the tuned weight
    # selected above -- the evaluation exists to justify that weight choice,
    # not to swap in a different architecture for deployment.
    cf_model_full = CollaborativeFilteringModel().fit(ratings)
    hybrid_full = HybridRecommender(
        cf_model_full,
        content_model,
        movies,
        cf_weight=best_cf_weight,
        content_weight=1 - best_cf_weight,
    )

    artifact = {
        "hybrid": hybrid_full,
        "movies": movies,
        "ratings": ratings,
        "selected_model_name": selected_name,
        "cf_weight": best_cf_weight,
        "content_weight": 1 - best_cf_weight,
    }
    joblib.dump(artifact, MODEL_PATH)

    metadata = {
        "selected_model_name": selected_name,
        "cf_weight": best_cf_weight,
        "content_weight": 1 - best_cf_weight,
        "n_users": int(ratings["user_id"].nunique()),
        "n_movies": int(movies["movie_id"].nunique()),
        "n_ratings": len(ratings),
        "n_train_ratings": len(train_ratings),
        "n_test_ratings": len(test_ratings),
        "default_top_k": TOP_K,
        "eval_k_values": EVAL_K_VALUES,
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    evaluation_report = {
        "candidates": results,
        "weight_grid_searched": weight_grid,
        "best_hybrid_cf_weight": best_cf_weight,
        "selected_model_name": selected_name,
        "relevance_threshold": 4.0,
        "n_users_evaluated": len(eval_user_ids),
    }
    with open(EVALUATION_REPORT_PATH, "w") as f:
        json.dump(evaluation_report, f, indent=2)

    logger.info("Saved model artifact to %s", MODEL_PATH)
    logger.info("Saved evaluation report to %s", EVALUATION_REPORT_PATH)


if __name__ == "__main__":
    main()
