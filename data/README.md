# Dataset note — this data is synthetic

`movies.csv` and `ratings.csv` are **generated, not real**, by
`generate_dataset.py`. No internet access was available in the environment
this project was built in, so the real [MovieLens
dataset](https://grouplens.org/datasets/movielens/) could not be
downloaded. See the main `README.md` §2 for the full rationale and
limitations.

## Shape

- `movies.csv`: 500 movies, each with 1-3 genres from a fixed 14-genre list.
- `ratings.csv`: ~20,800 ratings from 300 users (20-120 ratings each),
  integers 1-5 (MovieLens ml-100k convention).

| File | Column | Description |
|---|---|---|
| `movies.csv` | `movie_id` | Unique movie identifier |
| `movies.csv` | `title` | Synthetic, original title with release year, e.g. `"Broken Covenant (2003)"` — not drawn from or resembling any real film |
| `movies.csv` | `genres` | Pipe-separated genres, e.g. `"Action|Crime|War"` |
| `ratings.csv` | `user_id` | Unique user identifier |
| `ratings.csv` | `movie_id` | References `movies.csv` |
| `ratings.csv` | `rating` | Integer 1-5 |
| `ratings.csv` | `timestamp` | Unix timestamp, spread over a ~2-year window |

## Signal built into the generator (so there is real structure to learn)

- **Per-user genre preference**: each user has a latent preference vector
  over the 14 genres (can be negative — genres they tend to dislike). This
  is the signal **content-based filtering** (TF-IDF over genres) can see
  and exploit directly.
- **Hidden taste factors**: each movie also has a 5-dimensional latent
  factor vector with **no visible metadata at all**, and each user a
  matching hidden preference vector. Content-based filtering is
  structurally blind to this signal (it only ever sees genres);
  **collaborative filtering** can still recover it indirectly from the
  pattern of who rated what highly. This is what gives the hybrid approach
  genuine complementary signal rather than two methods discovering the same
  thing twice — see the model-comparison results in the main README.
- **Movie "quality"**: a latent popularity term so some movies are broadly
  well-liked regardless of genre or taste match.
- **Realistic noise**: Gaussian noise added to the combined signal before
  rounding to an integer 1-5 rating, so the data is learnable but not
  deterministic.

Regenerate at any time with a fixed seed for reproducibility:

```bash
python data/generate_dataset.py
```
