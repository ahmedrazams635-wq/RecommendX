"""Central configuration: paths, dataset shape, hybrid weights, random seed."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"

MOVIES_PATH = DATA_DIR / "movies.csv"
RATINGS_PATH = DATA_DIR / "ratings.csv"
MODEL_PATH = MODELS_DIR / "recommender.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
EVALUATION_REPORT_PATH = REPORTS_DIR / "evaluation_report.json"

RANDOM_SEED = 42

# --- Synthetic dataset shape (kept in sync with data/generate_dataset.py) ---
NUM_USERS = 300
NUM_MOVIES = 500
GENRES = [
    "Action", "Adventure", "Animation", "Comedy", "Crime", "Documentary",
    "Drama", "Fantasy", "Horror", "Mystery", "Romance", "Sci-Fi",
    "Thriller", "War",
]
MIN_RATINGS_PER_USER = 20
MAX_RATINGS_PER_USER = 120

# --- Recommendation engine configuration ---
TOP_K = 10  # default number of recommendations returned
CF_NEIGHBORS = 30  # number of similar users considered in collaborative filtering
HYBRID_CF_WEIGHT = 0.6  # weight given to collaborative filtering in the hybrid blend
HYBRID_CONTENT_WEIGHT = 0.4  # weight given to content-based filtering in the hybrid blend
MIN_RATINGS_FOR_CF = 5  # below this many ratings, a user falls back to content-only

TEST_HOLDOUT_FRACTION = 0.2  # fraction of each user's ratings held out for evaluation
EVAL_K_VALUES = [5, 10]  # k values used for precision@k / recall@k

USER_ID_COL = "user_id"
MOVIE_ID_COL = "movie_id"
RATING_COL = "rating"
TIMESTAMP_COL = "timestamp"
