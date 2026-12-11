"""User habits -> recommendation inputs, history aggregation, small helpers."""

import time
from collections import Counter
from datetime import datetime, timedelta
from math import log1p

from ai_engine import recommender as ai

from . import db
from .i18n import GENRES_VI
from .models import Interaction, Movie

VIEW_TYPES = ('click', 'watch')
REACTION_TYPES = ('like', 'dislike')
GENRE_LABELS = GENRES_VI  # Vietnamese genre names (English = TMDB names)
# Blender Foundation open movies (CC-BY), official uploads: played when a film has no trailer.
DEMO_VIDEOS = [
    ('aqz-KE-bpKQ', 'Big Buck Bunny'),
    ('eRsGyueVLvQ', 'Sintel'),
    ('R6MlUcmOul8', 'Tears of Steel'),
]


def catalog():
    return Movie.query.order_by(Movie.movieId).all()


def user_interactions(user_id):
    return (
        Interaction.query.filter(Interaction.userId == user_id)
        .order_by(Interaction.timestamp.desc(), Interaction.id.desc())
        .all()
    )


def get_user_preferences(user_id):
    rows = Interaction.query.filter(
        Interaction.userId == user_id, Interaction.interaction_type.like('preference:%')
    ).all()
    return [row.interaction_type.split(':', 1)[1] for row in rows]


def has_pending_preferences(user_id):
    return (
        Interaction.query.filter_by(userId=user_id, interaction_type='onboarding_pending').first() is not None
    )


def movie_stats(interactions):
    """movieId -> aggregated signals for one user (interactions newest first)."""
    stats = {}
    for row in interactions:
        if row.movieId is None:
            continue
        item = stats.setdefault(
            row.movieId,
            {
                'clicks': 0,
                'watches': 0,
                'seconds': 0,
                'best_seconds': 0,
                'last_ts': 0,
                'first_ts': None,
                'reaction': None,
                'rating': None,
                'watch_later': False,
            },
        )
        kind = row.interaction_type
        if kind in VIEW_TYPES:
            item['clicks' if kind == 'click' else 'watches'] += 1
            seconds = max(0, row.watch_duration or 0) if kind == 'watch' else 0
            item['seconds'] += seconds
            item['best_seconds'] = max(item['best_seconds'], seconds)
            item['last_ts'] = max(item['last_ts'], row.timestamp or 0)
            item['first_ts'] = min(item['first_ts'] or row.timestamp or 0, row.timestamp or 0)
        elif kind in REACTION_TYPES and item['reaction'] is None:
            item['reaction'] = kind  # newest wins
        elif kind == 'rate' and item['rating'] is None and row.rating:
            item['rating'] = int(row.rating)
        elif kind == 'watch_later':
            item['watch_later'] = True
    return stats


def habit_weights(stats):
    """Weights of the taste profile and the set of movies never to recommend.

    Watching more/longer, liking and rating high raise a movie's weight.
    Disliked or 1-2 star movies are left out of the profile.
    """
    weights, exclude = {}, set()
    for mid, item in stats.items():
        viewed = item['clicks'] or item['watches']
        if viewed:
            exclude.add(mid)
        if item['reaction'] == 'dislike':
            exclude.add(mid)
            continue
        if item['rating'] is not None and item['rating'] <= 2:
            continue
        weight = 0.0
        if viewed:
            weight = 1 + log1p(max(item['clicks'], item['watches'])) + log1p(item['seconds'] / 60)
        if item['reaction'] == 'like':
            weight += 1.5
        if item['rating'] is not None:
            weight += (item['rating'] - 3) * 0.75
        if weight > 0:
            weights[mid] = weight
    return weights, exclude


def build_recommendations(user_id, movies=None):
    """50 candidates from the user's habits (stage 1 of the website flow)."""
    movies = movies if movies is not None else catalog()
    stats = movie_stats(user_interactions(user_id))
    weights, exclude = habit_weights(stats)
    candidates = ai.generate_candidate_movies(movies, get_user_preferences(user_id), weights, exclude)
    return candidates, weights, stats


def progress_percent(movie, seconds):
    if not movie.runtime:
        return None
    return min(100, round(seconds * 100 / (movie.runtime * 60)))


def history_items(user_id):
    stats = movie_stats(user_interactions(user_id))
    viewed = {mid: item for mid, item in stats.items() if item['clicks'] or item['watches']}
    movies = {m.movieId: m for m in Movie.query.filter(Movie.movieId.in_(viewed)).all()} if viewed else {}
    items = []
    for mid, item in viewed.items():
        movie = movies.get(mid)
        if movie is None:
            continue
        items.append(
            dict(
                item,
                movie=movie,
                views=max(item['clicks'], item['watches']),
                progress=progress_percent(movie, item['best_seconds']),
            )
        )
    items.sort(key=lambda entry: -entry['last_ts'])
    return items


def group_by_day(items, now=None):
    now = now or datetime.now()
    today = now.date()
    groups = {'Hôm nay': [], 'Hôm qua': [], 'Tuần này': [], 'Trước đó': []}
    for item in items:
        day = datetime.fromtimestamp(item['last_ts']).date()
        if day >= today:
            groups['Hôm nay'].append(item)
        elif day == today - timedelta(days=1):
            groups['Hôm qua'].append(item)
        elif day > today - timedelta(days=7):
            groups['Tuần này'].append(item)
        else:
            groups['Trước đó'].append(item)
    return [(label, entries) for label, entries in groups.items() if entries]


def continue_watching(user_id, limit=10):
    return [
        item for item in history_items(user_id) if item['progress'] is not None and 3 <= item['progress'] < 90
    ][:limit]


def taste_genres(weights, movies_by_id, preferred):
    counter = Counter()
    for mid, weight in weights.items():
        movie = movies_by_id.get(mid)
        if movie:
            for genre in movie.genre_list:
                counter[genre] += weight
    for genre in preferred:
        counter[genre] += 1
    return counter.most_common()


def set_single(user_id, movie_id, kind, rating=None):
    """Keep at most one row of `kind` per user+movie."""
    Interaction.query.filter_by(userId=user_id, movieId=movie_id, interaction_type=kind).delete()
    db.session.add(
        Interaction(
            userId=user_id, movieId=movie_id, interaction_type=kind, rating=rating, timestamp=int(time.time())
        )
    )


def demo_video_for(movie):
    video_id, title = DEMO_VIDEOS[movie.movieId % len(DEMO_VIDEOS)]
    return video_id, title
