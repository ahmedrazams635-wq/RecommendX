from __future__ import annotations

from src.collaborative import CollaborativeFilteringModel


def test_fit_builds_expected_shapes(sample_ratings):
    model = CollaborativeFilteringModel().fit(sample_ratings)
    assert model.rating_matrix.shape == (3, 6)  # 3 users, 6 distinct rated movies
    assert model.similarity.shape == (3, 3)


def test_user_is_not_own_neighbor(sample_ratings):
    model = CollaborativeFilteringModel().fit(sample_ratings)
    for i in range(len(model.user_ids)):
        assert model.similarity[i, i] == 0.0


def test_similar_taste_users_have_higher_similarity(sample_ratings):
    """User 1 and user 2 share taste (both love action, dislike rom-com);
    user 3 is the opposite. Similarity(1, 2) should exceed similarity(1, 3).
    """
    model = CollaborativeFilteringModel().fit(sample_ratings)
    sim_1_2 = model.similarity[model._user_index[1], model._user_index[2]]
    sim_1_3 = model.similarity[model._user_index[1], model._user_index[3]]
    assert sim_1_2 > sim_1_3


def test_predict_scores_excludes_already_rated_movies(sample_ratings):
    model = CollaborativeFilteringModel().fit(sample_ratings)
    scores = model.predict_scores(1)
    rated = model.rated_movie_ids(1)
    assert rated.isdisjoint(scores.keys())


def test_predict_scores_are_within_rating_bounds(sample_ratings):
    model = CollaborativeFilteringModel().fit(sample_ratings)
    scores = model.predict_scores(1)
    assert all(1.0 <= s <= 5.0 for s in scores.values())


def test_unknown_user_returns_empty(sample_ratings):
    model = CollaborativeFilteringModel().fit(sample_ratings)
    assert model.predict_scores(999) == {}
    assert model.n_ratings_for_user(999) == 0
    assert model.rated_movie_ids(999) == set()


def test_similar_users_ranks_user_2_above_user_3_for_user_1(sample_ratings):
    model = CollaborativeFilteringModel().fit(sample_ratings)
    neighbors = model.similar_users(1, top_n=2)
    neighbor_ids = [uid for uid, _ in neighbors]
    assert neighbor_ids[0] == 2
