"""Load and validate the raw movies/ratings CSVs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

MOVIE_REQUIRED_COLUMNS = ["movie_id", "title", "genres"]
RATING_REQUIRED_COLUMNS = ["user_id", "movie_id", "rating", "timestamp"]


class DataValidationError(ValueError):
    """Raised when the raw movies or ratings data fails a schema/sanity check."""


def load_movies(path: str | Path) -> pd.DataFrame:
    """Load and validate movies.csv.

    Checks for missing columns, an empty file, missing values, and duplicate
    movie IDs, so a bad file fails loudly here rather than confusingly
    downstream in the recommendation engine.
    """
    path = Path(path)
    if not path.exists():
        raise DataValidationError(
            f"Movies file not found at {path}. Run `python data/generate_dataset.py` first."
        )

    df = pd.read_csv(path)
    if df.empty:
        raise DataValidationError("Movies file is empty.")

    missing_cols = set(MOVIE_REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise DataValidationError(f"Movies file missing required columns: {sorted(missing_cols)}")

    before = len(df)
    df = df.drop_duplicates(subset=["movie_id"]).copy()
    dropped_dupes = before - len(df)

    before = len(df)
    df = df.dropna(subset=["movie_id", "title", "genres"]).copy()
    dropped_na = before - len(df)

    if dropped_dupes or dropped_na:
        import logging

        logging.getLogger("recommendx.data").warning(
            "Movies: dropped %d duplicate movie_id rows and %d rows with missing values.",
            dropped_dupes,
            dropped_na,
        )

    df["movie_id"] = df["movie_id"].astype(int)
    df["genres"] = df["genres"].fillna("(no genres listed)")
    return df.reset_index(drop=True)


def load_ratings(path: str | Path, valid_movie_ids: set[int] | None = None) -> pd.DataFrame:
    """Load and validate ratings.csv.

    Checks for missing columns, an empty file, out-of-range ratings,
    duplicate (user_id, movie_id) pairs, and ratings referencing a movie_id
    not present in the movies table.
    """
    path = Path(path)
    if not path.exists():
        raise DataValidationError(
            f"Ratings file not found at {path}. Run `python data/generate_dataset.py` first."
        )

    df = pd.read_csv(path)
    if df.empty:
        raise DataValidationError("Ratings file is empty.")

    missing_cols = set(RATING_REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise DataValidationError(
            f"Ratings file missing required columns: {sorted(missing_cols)}"
        )

    before = len(df)
    df = df.dropna(subset=RATING_REQUIRED_COLUMNS).copy()
    dropped_na = before - len(df)

    before = len(df)
    df = df.drop_duplicates(subset=["user_id", "movie_id"]).copy()
    dropped_dupes = before - len(df)

    if (df["rating"] < 1).any() or (df["rating"] > 5).any():
        raise DataValidationError("'rating' contains values outside the expected 1-5 range.")

    if valid_movie_ids is not None:
        before = len(df)
        df = df[df["movie_id"].isin(valid_movie_ids)].copy()
        dropped_orphans = before - len(df)
    else:
        dropped_orphans = 0

    if dropped_na or dropped_dupes or dropped_orphans:
        import logging

        logging.getLogger("recommendx.data").warning(
            "Ratings: dropped %d rows with missing values, %d duplicate "
            "(user_id, movie_id) rows, %d rows referencing unknown movies.",
            dropped_na,
            dropped_dupes,
            dropped_orphans,
        )

    df["user_id"] = df["user_id"].astype(int)
    df["movie_id"] = df["movie_id"].astype(int)
    df["rating"] = df["rating"].astype(float)
    return df.reset_index(drop=True)


def load_dataset(
    movies_path: str | Path, ratings_path: str | Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and cross-validate movies and ratings together."""
    movies = load_movies(movies_path)
    ratings = load_ratings(ratings_path, valid_movie_ids=set(movies["movie_id"]))
    return movies, ratings
