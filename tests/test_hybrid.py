from __future__ import annotations

from src.collaborative import CollaborativeFilteringModel
from src.content_based import ContentBasedModel
from src.hybrid import HybridRecommender, blend_score


def test_blend_score_averages_both_signals():
    # cf_raw=5 -> normalized 1.0; content_raw=0.5 -> normalized 0.5
    score = blend_score(cf_raw=5.0, content_raw=0.5, cf_weight=0.5, content_weight=0.5)
    assert score == 0.75


def test_blend_score_falls_back_to_cf_only():
    score = blend_score(cf_raw=3.0, content_raw=None, cf_weight=0.6, content_weight=0.4)
    assert score == 0.5  # (3-1)/4


def test_blend_score_falls_back_to_content_only():
    score = blend_score(cf_raw=None, content_raw=0.8, cf_weight=0.6, content_weight=0.4)
    assert score == 0.8


def test_blend_score_none_when_no_signal():
    assert blend_score(None, None, 0.5, 0.5) is None


def test_blend_score_clips_negative_content_similarity():
    score = blend_score(cf_raw=None, content_raw=-0.3, cf_weight=0.5, content_weight=0.5)
    assert score == 0.0


def _build_hybrid(sample_movies, sample_ratings, **weights):
    cf = CollaborativeFilteringModel().fit(sample_ratings)
    content = ContentBasedModel().fit(sample_movies)
    return HybridRecommender(cf, content, sample_movies, **weights)


def test_recommend_excludes_already_rated_movies(sample_movies, sample_ratings):
    hybrid = _build_hybrid(sample_movies, sample_ratings)
    recs = hybrid.recommend(1, sample_ratings, top_k=10)
    rated = set(sample_ratings.loc[sample_ratings["user_id"] == 1, "movie_id"])
    assert all(r.movie_id not in rated for r in recs)


def test_recommend_returns_at_most_top_k(sample_movies, sample_ratings):
    hybrid = _build_hybrid(sample_movies, sample_ratings)
    recs = hybrid.recommend(1, sample_ratings, top_k=1)
    assert len(recs) <= 1


def test_recommend_is_sorted_descending_by_score(sample_movies, sample_ratings):
    hybrid = _build_hybrid(sample_movies, sample_ratings)
    recs = hybrid.recommend(1, sample_ratings, top_k=10)
    scores = [r.score for r in recs]
    assert scores == sorted(scores, reverse=True)


def test_recommend_includes_explanation_text(sample_movies, sample_ratings):
    hybrid = _build_hybrid(sample_movies, sample_ratings)
    recs = hybrid.recommend(1, sample_ratings, top_k=10)
    assert all(isinstance(r.explanation, str) and len(r.explanation) > 0 for r in recs)


def test_recommend_unknown_user_returns_empty_list(sample_movies, sample_ratings):
    hybrid = _build_hybrid(sample_movies, sample_ratings)
    recs = hybrid.recommend(999, sample_ratings, top_k=10)
    assert recs == []


def test_to_dict_round_trips_fields(sample_movies, sample_ratings):
    hybrid = _build_hybrid(sample_movies, sample_ratings)
    recs = hybrid.recommend(1, sample_ratings, top_k=10)
    assert recs, "expected at least one recommendation for this fixture"
    d = recs[0].to_dict()
    assert set(d) == {
        "movie_id",
        "title",
        "genres",
        "score",
        "cf_score",
        "content_score",
        "explanation",
    }
