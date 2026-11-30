"""Generate exploratory and evaluation charts into reports/.

Run directly after train.py:
    python src/plots.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import EVALUATION_REPORT_PATH, MOVIES_PATH, RATINGS_PATH, REPORTS_DIR
from src.data_loading import load_dataset


def plot_rating_distribution(ratings) -> Path:
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = ratings["rating"].value_counts().sort_index()
    ax.bar(counts.index.astype(str), counts.values, color="#4C72B0")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Count")
    ax.set_title("Rating distribution")
    fig.tight_layout()
    path = REPORTS_DIR / "rating_distribution.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_genre_popularity(movies) -> Path:
    genre_counts = movies["genres"].str.split("|").explode().value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(genre_counts.index, genre_counts.values, color="#55A868")
    ax.set_xlabel("Number of movies")
    ax.set_title("Movies per genre")
    fig.tight_layout()
    path = REPORTS_DIR / "genre_popularity.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_model_comparison() -> Path | None:
    if not EVALUATION_REPORT_PATH.exists():
        return None
    with open(EVALUATION_REPORT_PATH) as f:
        report = json.load(f)

    candidates = report["candidates"]
    names = list(candidates.keys())
    precisions_at_10 = [candidates[n]["precision"]["10"] for n in names]

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#C44E52" if n == report["selected_model_name"] else "#4C72B0" for n in names]
    ax.barh(names, precisions_at_10, color=colors)
    ax.set_xlabel("Precision@10")
    ax.set_title("Model comparison (red = selected)")
    fig.tight_layout()
    path = REPORTS_DIR / "model_comparison.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    movies, ratings = load_dataset(MOVIES_PATH, RATINGS_PATH)
    plot_rating_distribution(ratings)
    plot_genre_popularity(movies)
    plot_model_comparison()
    print(f"Wrote charts to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
