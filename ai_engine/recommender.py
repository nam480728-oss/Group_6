"""Load the trained model and recommend with the website's own (TMDB) movie IDs.

Website flow (no browser-session context any more):
1. generate_candidate_movies: from the user's habits (watched, liked, rated,
   chosen genres) build 50 candidates with the trained movie embeddings +
   genres, excluding movies already watched or disliked.
2. pick_random: every page load shows 10 random movies out of those 50.
Also: similar_movies for "Related movies" and an explanation per candidate
("Because you watched X").
"""

import logging
import pickle
import random
from pathlib import Path

import h5py
import numpy as np

from .title_match import build_title_index, match_title

logger = logging.getLogger(__name__)
base_dir = Path(__file__).resolve().parent
artifacts_path = base_dir / 'model_artifacts.pkl'
weights_path = base_dir / 'recommender_weights.weights.h5'

CANDIDATE_LIMIT = 50
DISPLAY_LIMIT = 10

# A broken TensorFlow install (e.g. TF 2.15 with NumPy 2.x raises AttributeError
# on import) must not take the whole website down: fall back to genre/database
# recommendations instead.
try:
    import tensorflow as tf
    from tensorflow.keras import layers, models

    tensorflow_error = None
except Exception as error:  # noqa: BLE001 - any import failure means "no model"
    tf = layers = models = None
    tensorflow_error = f'TensorFlow could not be imported: {type(error).__name__}: {error}'
    logger.warning(tensorflow_error)


def build_recommender_net(num_users, num_movies, embedding_size=64):
    """Create the network; defined lazily so the module imports without TensorFlow."""

    class RecommenderNet(models.Model):
        def __init__(self):
            super().__init__()
            self.user_embedding = layers.Embedding(num_users, embedding_size)
            self.movie_embedding = layers.Embedding(num_movies, embedding_size)
            self.concatenate = layers.Concatenate()
            self.bn0 = layers.BatchNormalization()
            self.dense1 = layers.Dense(128, activation='relu')
            self.bn1 = layers.BatchNormalization()
            self.dropout1 = layers.Dropout(0.3)
            self.dense2 = layers.Dense(64, activation='relu')
            self.bn2 = layers.BatchNormalization()
            self.dropout2 = layers.Dropout(0.2)
            self.dense3 = layers.Dense(32, activation='relu')
            self.output_layer = layers.Dense(1, activation='sigmoid')

        def call(self, inputs, training=False):
            user = self.user_embedding(inputs[:, 0])
            movie = self.movie_embedding(inputs[:, 1])
            x = self.concatenate([user, movie])
            x = self.bn0(x, training=training)
            x = self.dense1(x)
            x = self.bn1(x, training=training)
            x = self.dropout1(x, training=training)
            x = self.dense2(x)
            x = self.bn2(x, training=training)
            x = self.dropout2(x, training=training)
            return self.output_layer(self.dense3(x))

    return RecommenderNet()


# Explicit paths support this Keras 3 export on TensorFlow/Keras 2 and 3.
# Optimizer slots are only needed to resume training, not for inference.
WEIGHT_GROUPS = {
    'user_embedding': ('layers/embedding', 1),
    'movie_embedding': ('layers/embedding_1', 1),
    'bn0': ('bn0', 4),
    'bn1': ('bn1', 4),
    'bn2': ('bn2', 4),
    'dense1': ('dense1', 2),
    'dense2': ('dense2', 2),
    'dense3': ('dense3', 2),
    'output_layer': ('layers/dense_3', 2),
}


def load_h5_weights(model, path):
    with h5py.File(path, 'r') as weights_file:
        for name, (group, count) in WEIGHT_GROUPS.items():
            getattr(model, name).set_weights([weights_file[f'{group}/vars/{i}'][:] for i in range(count)])


artifacts = {}
user2user_encoded = {}
movie2movie_encoded = {}
movie_map = {}
popular_movies = []
model = None
model_loaded = False
load_error = None
try:
    # Only load the trusted artifact distributed with this project.
    with artifacts_path.open('rb') as file:
        artifacts = pickle.load(file)
    user2user_encoded = artifacts['user2user_encoded']
    movie2movie_encoded = artifacts['movie2movie_encoded']
    movie_map = artifacts['movie_map']
    popular_movies = artifacts.get('popular_movies', [])
    if tensorflow_error:
        raise ImportError(tensorflow_error)
    model = build_recommender_net(artifacts['num_users'], artifacts['num_movies'])
    # A real call creates every variable, including under Keras 3.
    model(tf.constant([[0, 0]], dtype=tf.int32), training=False)
    load_h5_weights(model, weights_path)
    model_loaded = True
    logger.info(
        'Loaded model_artifacts.pkl and all %s model tensors from %s', len(model.weights), weights_path.name
    )
except (ImportError, OSError, ValueError, KeyError, TypeError, EOFError, pickle.UnpicklingError) as error:
    load_error = str(error)
    logger.warning('AI artifacts could not be loaded; using database recommendations: %s', error)


def get_recommend_movie_ids(raw_user_id, limit=10):
    """Return TRAINING movie IDs for a verified TRAINING user ID (full network).

    Website accounts are not MovieLens users, so the website uses the learned
    movie embeddings instead (generate_candidate_movies).
    """
    if not model_loaded or raw_user_id is None or int(raw_user_id) not in user2user_encoded:
        return [int(mid) for mid in popular_movies[:limit]]
    encoded_movies = np.array(list(movie2movie_encoded.values()), dtype=np.int32)
    inputs = np.column_stack(
        [
            np.full(len(encoded_movies), user2user_encoded[int(raw_user_id)], dtype=np.int32),
            encoded_movies,
        ]
    )
    scores = model.predict(inputs, verbose=0).flatten()
    return [
        int(movie_map[int(encoded_movies[i])]['movie_id']) for i in np.argsort(-scores, kind='stable')[:limit]
    ]


# ---------------------------------------------------------------------------
# Website movie  <->  training movie mapping (cached)
# ---------------------------------------------------------------------------
_index_cache = {}
_mapping_cache = {}
_embedding_cache = {}


def _title_index():
    key = id(movie_map)
    if key not in _index_cache:
        _index_cache.clear()
        _index_cache[key] = build_title_index(movie_map)
    return _index_cache[key]


def map_catalog_movies(catalog):
    """website movieId -> encoded training id. Title + year; never equal numeric IDs."""
    signature = (id(movie_map), tuple((m.movieId, m.title, m.release_date) for m in catalog))
    if signature not in _mapping_cache:
        if len(_mapping_cache) > 8:
            _mapping_cache.clear()
        index = _title_index()
        mapping = {}
        for movie in catalog:
            encoded = match_title(index, movie.title, movie.release_date.year if movie.release_date else None)
            if encoded is not None:
                mapping[movie.movieId] = encoded
        _mapping_cache[signature] = mapping
    return _mapping_cache[signature]


def _normalized_embeddings():
    key = id(model)
    if key not in _embedding_cache:
        _embedding_cache.clear()
        embeddings = model.movie_embedding.get_weights()[0]
        _embedding_cache[key] = embeddings / np.maximum(
            np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-12
        )
    return _embedding_cache[key]


def catalog_vectors(catalog):
    """website movieId -> unit embedding vector, only for movies the model knows."""
    if not model_loaded:
        return {}
    normalized = _normalized_embeddings()
    return {mid: normalized[encoded] for mid, encoded in map_catalog_movies(catalog).items()}


def movie_genres(movie):
    return {genre.strip().casefold() for genre in (movie.genres or '').split(',') if genre.strip()}


def _genre_overlap(a, b):
    union = a | b
    return len(a & b) / len(union) if union else 0.0


# ---------------------------------------------------------------------------
# Stage 1: 50 candidates from long-term habits
# ---------------------------------------------------------------------------
def generate_candidate_movies(
    catalog, preferred_genres, history_weights, exclude_ids=(), limit=CANDIDATE_LIMIT
):
    """Return up to `limit` dicts, best first.

    history_weights: {movieId: weight > 0} built from watching, likes and ratings.
    exclude_ids: movies never to recommend (already watched, disliked).
    Each item: movie_id, score, source, because_movie_id, because_genre.
    """
    catalog = sorted(catalog, key=lambda movie: movie.movieId)
    by_id = {movie.movieId: movie for movie in catalog}
    exclude = set(exclude_ids)
    preferred = {genre.casefold() for genre in preferred_genres}
    history = {mid: weight for mid, weight in history_weights.items() if mid in by_id and weight > 0}
    pool = [movie for movie in catalog if movie.movieId not in exclude and movie.movieId not in history]

    if not preferred and not history:
        # Skipped onboarding and no history yet: most popular films.
        pool.sort(key=lambda m: (-(m.popularity or 0), -(m.rating_avg or 0), m.movieId))
        return [
            dict(
                movie_id=m.movieId, score=None, source='popularity', because_movie_id=None, because_genre=None
            )
            for m in pool[:limit]
        ]

    vectors = catalog_vectors(catalog)
    # Cold start: movies of the chosen genres seed the learned embedding profile.
    seeds = history or {
        m.movieId: len(movie_genres(m) & preferred) for m in catalog if movie_genres(m) & preferred
    }
    seed_vectors = [(mid, vectors[mid], weight) for mid, weight in seeds.items() if mid in vectors]
    profile = None
    if seed_vectors:
        profile = np.average(
            [vec for _, vec, _ in seed_vectors], axis=0, weights=[weight for _, _, weight in seed_vectors]
        )
        norm = np.linalg.norm(profile)
        profile = profile / norm if norm > 1e-12 else None

    genre_weights = {genre: 1.0 for genre in preferred}
    total_history = sum(history.values()) or 1
    for mid, weight in history.items():
        for genre in movie_genres(by_id[mid]):
            genre_weights[genre] = genre_weights.get(genre, 0) + weight / total_history
    genre_total = sum(genre_weights.values()) or 1
    history_vectors = [(mid, vectors[mid]) for mid in history if mid in vectors]

    results = []
    for movie in pool:
        genres = movie_genres(movie)
        genre_score = sum(genre_weights.get(g, 0) for g in genres) / genre_total
        because_movie = because_genre = None
        if profile is not None and movie.movieId in vectors:
            affinity = (float(np.clip(vectors[movie.movieId] @ profile, -1, 1)) + 1) / 2
            # Explicit genre choices dominate cold start; habits dominate later.
            model_weight = 0.75 if history else 0.4
            score = model_weight * affinity + (1 - model_weight) * genre_score
            source = 'trained_movie_embedding'
            if history_vectors:
                because_movie = max(
                    history_vectors, key=lambda item: float(item[1] @ vectors[movie.movieId])
                )[0]
        else:
            score = 0.6 * genre_score
            source = 'genres' if genre_score else 'popularity'
        if because_movie is None and history:
            # Closest history movie by shared genres (ties: the more important one).
            best = max(
                history, key=lambda mid: (_genre_overlap(genres, movie_genres(by_id[mid])), history[mid])
            )
            if _genre_overlap(genres, movie_genres(by_id[best])) > 0:
                because_movie = best
        if because_movie is None:
            shared = (
                [genre for genre in movie.genre_list if genre.casefold() in genre_weights]
                if hasattr(movie, 'genre_list')
                else []
            )
            because_genre = max(shared, key=lambda g: genre_weights[g.casefold()]) if shared else None
        results.append(
            dict(
                movie_id=movie.movieId,
                score=score,
                source=source,
                because_movie_id=because_movie,
                because_genre=because_genre,
            )
        )
    results.sort(
        key=lambda item: (-item['score'], -(by_id[item['movie_id']].rating_avg or 0), item['movie_id'])
    )
    return results[:limit]


def pick_random(candidates, limit=DISPLAY_LIMIT, rng=None):
    """Stage 2: a fresh random sample of the candidates on every page load. No scoring."""
    rng = rng or random
    return rng.sample(list(candidates), min(limit, len(candidates)))


# ---------------------------------------------------------------------------
# Movie-to-movie similarity ("Related movies")
# ---------------------------------------------------------------------------
def similar_movies(catalog, movie_id, limit=12, exclude_ids=()):
    by_id = {movie.movieId: movie for movie in catalog}
    target = by_id.get(movie_id)
    if target is None:
        return []
    exclude = set(exclude_ids) | {movie_id}
    vectors = catalog_vectors(catalog)
    target_genres = movie_genres(target)
    results = []
    for movie in catalog:
        if movie.movieId in exclude:
            continue
        overlap = _genre_overlap(target_genres, movie_genres(movie))
        if movie_id in vectors and movie.movieId in vectors:
            cosine = float(np.clip(vectors[movie_id] @ vectors[movie.movieId], -1, 1))
            score, source = 1 + 0.8 * (cosine + 1) / 2 + 0.2 * overlap, 'trained_movie_embedding'
        else:
            # Below every embedding match; ordered by genres then rating.
            score, source = overlap + (movie.rating_avg or 0) / 100, 'genres'
        if source == 'genres' and overlap == 0:
            continue
        results.append(dict(movie_id=movie.movieId, score=score, source=source))
    results.sort(key=lambda item: (-item['score'], item['movie_id']))
    return results[:limit]


def get_model_status(catalog):
    return {
        'model_loaded': model_loaded,
        'artifacts_file': artifacts_path.name,
        'weights_file': weights_path.name,
        'loaded_weight_tensors': len(model.weights) if model_loaded else 0,
        'training_users': len(user2user_encoded),
        'training_movies': len(movie2movie_encoded),
        'catalog_movies': len(catalog),
        'matched_catalog_movies': len(map_catalog_movies(catalog)),
        'website_strategy': 'habit_candidates_50_then_random_10',
        'load_error': load_error,
    }
