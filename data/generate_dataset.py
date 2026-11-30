"""Generate a synthetic but realistic MovieLens-style ratings dataset.

No internet access was available while building this project, so the real
MovieLens dataset (https://grouplens.org/datasets/movielens/) could not be
downloaded. This script generates a **synthetic** dataset with the same
schema as MovieLens (`movies.csv`: movie_id, title, genres; `ratings.csv`:
user_id, movie_id, rating, timestamp) and genuine latent structure for a
recommender to learn, rather than pure randomness:

- Every movie has 1-3 genres drawn from a fixed genre list (pipe-separated,
  exactly like MovieLens, e.g. "Action|Sci-Fi").
- Every user has a latent per-genre preference vector, so ratings are not
  random: a user who prefers "Comedy" and dislikes "Horror" will
  systematically rate comedies higher than horror movies. This is the
  signal content-based filtering (TF-IDF over genres) can see and exploit.
- Every movie ALSO has a latent "hidden taste" factor vector (5 dimensions)
  with no visible metadata at all, and every user a matching hidden
  preference vector. This models the real-world fact that people's taste
  isn't fully explained by genre tags (e.g. shared appreciation for a
  particular director's pacing, or a niche cross-genre sensibility) --
  content-based filtering, which only ever sees genres, is structurally
  blind to this signal, while collaborative filtering can still pick it up
  indirectly from similar users' rating patterns. This is what gives the
  hybrid approach genuine complementary signal to combine, rather than two
  methods discovering the same thing twice.
- Movies also have a latent "quality" (popularity) term, so some movies are
  broadly well-liked regardless of genre, which is what collaborative
  filtering exploits.
- Ratings are integers 1-5 (MovieLens ml-100k convention), with Gaussian
  noise added to the combined preference signal before rounding/clipping,
  so the data is learnable but not deterministic.

This is clearly synthetic data, not real user behavior, and is documented
as such in the main README and data/README.md.

Run directly to (re)generate data/movies.csv and data/ratings.csv:
    python data/generate_dataset.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import (
    GENRES,
    MAX_RATINGS_PER_USER,
    MIN_RATINGS_PER_USER,
    MOVIES_PATH,
    NUM_MOVIES,
    NUM_USERS,
    RANDOM_SEED,
    RATINGS_PATH,
)

# Dimensionality of the "hidden taste" latent factors (see module docstring
# below): signal that collaborative filtering can discover from rating
# patterns but that content-based filtering, which only sees genres, cannot.
N_HIDDEN_FACTORS = 5

# Word banks used to assemble original, non-copyrighted synthetic movie
# titles (e.g. "The Silent Horizon", "Midnight Protocol"). No titles are
# drawn from or resemble any real film.
_ADJECTIVES = [
    "Silent", "Last", "Broken", "Hidden", "Crimson", "Distant", "Final",
    "Lost", "Golden", "Forgotten", "Restless", "Endless", "Secret",
    "Shattered", "Wild", "Frozen", "Burning", "Quiet", "Radiant", "Fading",
]
_NOUNS = [
    "Horizon", "Protocol", "Kingdom", "Harbor", "Legacy", "Signal",
    "Garden", "Empire", "Shadow", "Voyage", "Covenant", "Frontier",
    "Echo", "Orbit", "Refuge", "Labyrinth", "Ember", "Current", "Verdict",
    "Paradox",
]
_PREFIXES = ["The", "", "", ""]  # mostly no prefix, occasionally "The X"


def _generate_titles(rng: np.random.Generator, n: int) -> list[str]:
    """Build n unique, original synthetic titles with a release year suffix."""
    titles: set[str] = set()
    years = rng.integers(1980, 2025, size=n * 2)
    i = 0
    while len(titles) < n:
        prefix = rng.choice(_PREFIXES)
        adj = rng.choice(_ADJECTIVES)
        noun = rng.choice(_NOUNS)
        base = f"{prefix} {adj} {noun}".strip()
        year = int(years[i % len(years)])
        title = f"{base} ({year})"
        titles.add(title)
        i += 1
    return sorted(titles)[:n]


def _generate_movies(rng: np.random.Generator) -> tuple[pd.DataFrame, np.ndarray]:
    titles = _generate_titles(rng, NUM_MOVIES)
    rows = []
    # Each movie gets a latent "quality" term (some movies are just broadly
    # well-liked, independent of genre) and 1-3 genres.
    quality = rng.normal(0, 0.6, size=NUM_MOVIES)
    for i in range(NUM_MOVIES):
        n_genres = rng.integers(1, 4)
        genres = rng.choice(GENRES, size=n_genres, replace=False)
        rows.append(
            {
                "movie_id": i + 1,
                "title": titles[i],
                "genres": "|".join(sorted(genres)),
                "_quality": quality[i],  # latent signal, dropped before saving
            }
        )
    # Hidden taste factors: not derived from genre at all, and never written
    # to movies.csv -- only collaborative filtering has any way to recover
    # this signal, from the pattern of who-rated-what-highly.
    hidden_factors = rng.normal(0, 1.0, size=(NUM_MOVIES, N_HIDDEN_FACTORS))
    return pd.DataFrame(rows), hidden_factors


def _generate_ratings(
    rng: np.random.Generator, movies: pd.DataFrame, hidden_factors: np.ndarray
) -> pd.DataFrame:
    genre_index = {g: i for i, g in enumerate(GENRES)}
    movie_genre_matrix = np.zeros((len(movies), len(GENRES)))
    for row in movies.itertuples():
        for g in row.genres.split("|"):
            movie_genre_matrix[row.Index, genre_index[g]] = 1.0

    quality = movies["_quality"].to_numpy()
    base_timestamp = int(time.mktime(time.strptime("2023-01-01", "%Y-%m-%d")))

    rows = []
    for user_id in range(1, NUM_USERS + 1):
        # Each user has a latent preference vector over genres (can be
        # negative, i.e. genres they tend to dislike) AND an independent
        # latent preference vector over the hidden (genre-invisible) factors.
        genre_pref = rng.normal(0, 1.0, size=len(GENRES))
        hidden_pref = rng.normal(0, 1.0, size=N_HIDDEN_FACTORS)
        n_ratings = rng.integers(MIN_RATINGS_PER_USER, MAX_RATINGS_PER_USER + 1)
        movie_ids = rng.choice(len(movies), size=n_ratings, replace=False)

        for mi in movie_ids:
            genre_vec = movie_genre_matrix[mi]
            n_g = max(1, genre_vec.sum())
            genre_affinity = (genre_pref @ genre_vec) / n_g
            hidden_affinity = float(np.dot(hidden_pref, hidden_factors[mi]) / N_HIDDEN_FACTORS)
            score = (
                3.0
                + 1.1 * genre_affinity
                + 1.1 * hidden_affinity
                + 0.5 * quality[mi]
                + rng.normal(0, 0.4)
            )
            rating = int(np.clip(round(score), 1, 5))
            # Timestamps spread over ~2 years, in a user-specific but
            # reproducible order (not meaningful beyond "some time ordering").
            ts = base_timestamp + int(rng.integers(0, 60 * 60 * 24 * 730))
            rows.append(
                {
                    "user_id": user_id,
                    "movie_id": int(movies.iloc[mi]["movie_id"]),
                    "rating": rating,
                    "timestamp": ts,
                }
            )

    df = pd.DataFrame(rows)
    return df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)


def generate(seed: int = RANDOM_SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    movies, hidden_factors = _generate_movies(rng)
    ratings = _generate_ratings(rng, movies, hidden_factors)
    movies = movies.drop(columns=["_quality"])
    return movies, ratings


def main() -> None:
    movies, ratings = generate()
    MOVIES_PATH.parent.mkdir(parents=True, exist_ok=True)
    movies.to_csv(MOVIES_PATH, index=False)
    ratings.to_csv(RATINGS_PATH, index=False)
    print(
        f"Wrote {len(movies):,} movies to {MOVIES_PATH} and "
        f"{len(ratings):,} ratings from {ratings['user_id'].nunique()} users "
        f"to {RATINGS_PATH}"
    )


if __name__ == "__main__":
    main()
