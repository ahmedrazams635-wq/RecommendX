from __future__ import annotations

import joblib
import pytest

from src.collaborative import CollaborativeFilteringModel
from src.content_based import ContentBasedModel
from src.hybrid import HybridRecommender
from src.predict import (
    ModelNotFoundError,
    MovieNotFoundError,
    UserNotFoundError,
    load_model_artifact,
    recommend_for_user,
    similar_movies_for,
)


@pytest.fixture
def artifact(sample_movies, sample_ratings):
    cf = CollaborativeFilteringModel().fit(sample_ratings)
    content = ContentBasedModel().fit(sample_movies)
    hybrid = HybridRecommender(cf, content, sample_movies)
    return {
        "hybrid": hybrid,
        "movies": sample_movies,
        "ratings": sample_ratings,
        "selected_model_name": "Hybrid (test)",
        "cf_weight": 0.5,
        "content_weight": 0.5,
    }


def test_load_model_artifact_missing_raises(tmp_path):
    with pytest.raises(ModelNotFoundError):
        load_model_artifact(tmp_path / "does_not_exist.joblib")


def test_load_model_artifact_round_trips(tmp_path, artifact):
    path = tmp_path / "model.joblib"
    joblib.dump(artifact, path)
    loaded = load_model_artifact(path)
    assert loaded["selected_model_name"] == "Hybrid (test)"


def test_recommend_for_user_known_user(artifact):
    result = recommend_for_user(artifact, user_id=1, top_k=3)
    assert result["user_id"] == 1
    assert result["n_ratings"] == 4
    assert len(result["recommendations"]) <= 3


def test_recommend_for_user_unknown_user_raises(artifact):
    with pytest.raises(UserNotFoundError):
        recommend_for_user(artifact, user_id=9999, top_k=3)


def test_similar_movies_for_known_movie(artifact):
    result = similar_movies_for(artifact, movie_id=1, top_n=3)
    assert result["movie_id"] == 1
    assert result["title"] == "Action One (2001)"
    assert all("similarity" in m for m in result["similar_movies"])


def test_similar_movies_for_unknown_movie_raises(artifact):
    with pytest.raises(MovieNotFoundError):
        similar_movies_for(artifact, movie_id=9999, top_n=3)
