from __future__ import annotations

import pandas as pd
import pytest

from src.data_loading import (
    DataValidationError,
    load_dataset,
    load_movies,
    load_ratings,
)


def test_load_movies_happy_path(tmp_movies_csv):
    df = load_movies(tmp_movies_csv)
    assert len(df) == 6
    assert set(df.columns) >= {"movie_id", "title", "genres"}


def test_load_movies_missing_file_raises(tmp_path):
    with pytest.raises(DataValidationError, match="not found"):
        load_movies(tmp_path / "does_not_exist.csv")


def test_load_movies_missing_column_raises(tmp_path):
    bad = pd.DataFrame([{"movie_id": 1, "title": "X"}])  # no genres column
    path = tmp_path / "movies.csv"
    bad.to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="missing required columns"):
        load_movies(path)


def test_load_movies_empty_file_raises(tmp_path):
    path = tmp_path / "movies.csv"
    pd.DataFrame(columns=["movie_id", "title", "genres"]).to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="empty"):
        load_movies(path)


def test_load_movies_drops_duplicate_ids(tmp_path):
    df = pd.DataFrame(
        [
            {"movie_id": 1, "title": "A", "genres": "Action"},
            {"movie_id": 1, "title": "A dup", "genres": "Action"},
            {"movie_id": 2, "title": "B", "genres": "Comedy"},
        ]
    )
    path = tmp_path / "movies.csv"
    df.to_csv(path, index=False)
    loaded = load_movies(path)
    assert len(loaded) == 2


def test_load_ratings_happy_path(tmp_ratings_csv):
    df = load_ratings(tmp_ratings_csv)
    assert len(df) == 12
    assert df["rating"].between(1, 5).all()


def test_load_ratings_out_of_range_raises(tmp_path):
    df = pd.DataFrame(
        [{"user_id": 1, "movie_id": 1, "rating": 7, "timestamp": 1}]
    )
    path = tmp_path / "ratings.csv"
    df.to_csv(path, index=False)
    with pytest.raises(DataValidationError, match="1-5 range"):
        load_ratings(path)


def test_load_ratings_drops_duplicates(tmp_path):
    df = pd.DataFrame(
        [
            {"user_id": 1, "movie_id": 1, "rating": 3, "timestamp": 1},
            {"user_id": 1, "movie_id": 1, "rating": 4, "timestamp": 2},
        ]
    )
    path = tmp_path / "ratings.csv"
    df.to_csv(path, index=False)
    loaded = load_ratings(path)
    assert len(loaded) == 1


def test_load_ratings_filters_unknown_movies(tmp_path):
    df = pd.DataFrame(
        [
            {"user_id": 1, "movie_id": 1, "rating": 3, "timestamp": 1},
            {"user_id": 1, "movie_id": 999, "rating": 4, "timestamp": 2},
        ]
    )
    path = tmp_path / "ratings.csv"
    df.to_csv(path, index=False)
    loaded = load_ratings(path, valid_movie_ids={1})
    assert len(loaded) == 1
    assert loaded.iloc[0]["movie_id"] == 1


def test_load_dataset_cross_validates(tmp_movies_csv, tmp_ratings_csv):
    movies, ratings = load_dataset(tmp_movies_csv, tmp_ratings_csv)
    assert set(ratings["movie_id"]).issubset(set(movies["movie_id"]))
