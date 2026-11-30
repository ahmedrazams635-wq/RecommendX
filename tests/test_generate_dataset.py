from __future__ import annotations

from data.generate_dataset import generate


def test_generate_is_reproducible_with_fixed_seed():
    movies_a, ratings_a = generate(seed=123)
    movies_b, ratings_b = generate(seed=123)
    assert movies_a.equals(movies_b)
    assert ratings_a.equals(ratings_b)


def test_generate_different_seeds_differ():
    _, ratings_a = generate(seed=1)
    _, ratings_b = generate(seed=2)
    assert not ratings_a["rating"].equals(ratings_b["rating"])


def test_movies_schema_and_no_missing_values():
    movies, _ = generate(seed=42)
    assert list(movies.columns) == ["movie_id", "title", "genres"]
    assert movies.isna().sum().sum() == 0
    assert movies["movie_id"].is_unique


def test_movies_have_one_to_three_genres():
    movies, _ = generate(seed=42)
    n_genres = movies["genres"].str.split("|").apply(len)
    assert n_genres.min() >= 1
    assert n_genres.max() <= 3


def test_ratings_schema_and_range():
    _, ratings = generate(seed=42)
    assert list(ratings.columns) == ["user_id", "movie_id", "rating", "timestamp"]
    assert ratings.isna().sum().sum() == 0
    assert ratings["rating"].min() >= 1
    assert ratings["rating"].max() <= 5
    assert (ratings["rating"] == ratings["rating"].astype(int)).all()


def test_ratings_reference_only_known_movies():
    movies, ratings = generate(seed=42)
    assert set(ratings["movie_id"]).issubset(set(movies["movie_id"]))


def test_no_duplicate_user_movie_pairs():
    _, ratings = generate(seed=42)
    assert not ratings.duplicated(subset=["user_id", "movie_id"]).any()
