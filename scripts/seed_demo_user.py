"""Create the demo account `namtest` / `123456` with a full viewing history.

Safe to run again: the old account and all its history are deleted and created
again; viewing times count back from the moment it runs (the last 21 days).

Taste: Science Fiction / Action + Crime / Drama, plus a few animated films.
Every film is matched to the model, so recommendations use the trained embeddings.

Usage (after `python seed_db.py --reset`):
    python scripts/seed_demo_user.py
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from werkzeug.security import generate_password_hash  # noqa: E402

from app import create_app, db  # noqa: E402
from app.models import Interaction, Movie, User  # noqa: E402

USERNAME = 'namtest'
PASSWORD = '123456'
PREFERRED_GENRES = ['Science Fiction', 'Action', 'Crime', 'Drama']

# (movieId, days ago, hour of day, number of views, % watched in the latest view,
#  stars 1-5 or None, 'like' / 'dislike' / None)
WATCHED = [
    # --- Science fiction / Action ---
    (603, 0, 21, 2, 100, 5, 'like'),  # The Matrix
    (280, 1, 20, 1, 100, 5, 'like'),  # Terminator 2
    (218, 2, 22, 1, 100, 4, None),  # The Terminator
    (11, 3, 19, 2, 100, 5, 'like'),  # Star Wars
    (1891, 3, 21, 1, 100, 5, 'like'),  # The Empire Strikes Back
    (348, 4, 23, 1, 100, 4, None),  # Alien
    (679, 5, 21, 1, 70, None, None),  # Aliens (in progress)
    (105, 6, 15, 1, 100, 4, 'like'),  # Back to the Future
    (165, 6, 18, 1, 55, None, None),  # Back to the Future Part II (in progress)
    (329, 8, 20, 1, 100, 4, None),  # Jurassic Park
    (78, 9, 22, 1, 40, None, None),  # Blade Runner (in progress)
    (562, 10, 21, 1, 100, None, 'like'),  # Die Hard
    (85, 12, 16, 1, 100, 4, None),  # Raiders of the Lost Ark
    (602, 13, 20, 1, 100, 3, None),  # Independence Day
    (607, 14, 19, 1, 8, 2, None),  # Men in Black (abandoned)
    (98, 15, 21, 1, 65, None, None),  # Gladiator (in progress)
    # --- Crime / Drama ---
    (238, 0, 14, 2, 100, 5, 'like'),  # The Godfather
    (680, 1, 23, 3, 100, 5, 'like'),  # Pulp Fiction
    (240, 2, 15, 1, 60, None, None),  # The Godfather: Part II (in progress)
    (769, 4, 20, 1, 100, 4, None),  # GoodFellas
    (278, 7, 21, 1, 100, 5, 'like'),  # The Shawshank Redemption
    (500, 9, 23, 1, 100, None, None),  # Reservoir Dogs
    (807, 11, 22, 1, 100, 4, None),  # Se7en
    (274, 16, 22, 1, 45, None, None),  # The Silence of the Lambs (in progress)
    (13, 18, 20, 1, 100, 4, None),  # Forrest Gump
    (597, 19, 20, 1, 12, 2, 'dislike'),  # Titanic (disliked)
    # --- Animation / Family ---
    (862, 5, 10, 1, 100, None, 'like'),  # Toy Story
    (8587, 17, 9, 1, 100, 4, None),  # The Lion King
    (812, 20, 10, 1, 5, None, None),  # Aladdin (abandoned)
]
WATCH_LATER = [
    694,
    197,
    857,
    2493,
    1366,
]  # The Shining, Braveheart, Saving Private Ryan, Princess Bride, Rocky


def day_start(now):
    local = time.localtime(now)
    return int(time.mktime((local.tm_year, local.tm_mon, local.tm_mday, 0, 0, 0, 0, 0, -1)))


def seed_demo_user(app=None, now=None):
    app = app or create_app()
    now = int(now or time.time())
    today = day_start(now)
    with app.app_context():
        old = User.query.filter_by(username=USERNAME).first()
        if old:
            Interaction.query.filter_by(userId=old.userId).delete()
            db.session.delete(old)
            db.session.commit()
        user = User(username=USERNAME, password_hash=generate_password_hash(PASSWORD))
        db.session.add(user)
        db.session.commit()

        rows = [
            Interaction(
                userId=user.userId, interaction_type=f'preference:{genre}', timestamp=today - 21 * 86400
            )
            for genre in PREFERRED_GENRES
        ]
        movies = {
            m.movieId: m
            for m in Movie.query.filter(Movie.movieId.in_([w[0] for w in WATCHED] + WATCH_LATER)).all()
        }
        missing = [mid for mid in [w[0] for w in WATCHED] + WATCH_LATER if mid not in movies]
        if missing:
            raise SystemExit(
                f'Thiếu phim trong database: {missing}. Hãy chạy python seed_db.py --reset trước.'
            )

        for mid, days_ago, hour, views, percent, stars, reaction in WATCHED:
            runtime_seconds = (movies[mid].runtime or 120) * 60
            for view in range(views):
                # Latest view on `days_ago`; earlier re-watches are 3 days apart going back.
                start = today - (days_ago + 3 * view) * 86400 + hour * 3600 + (mid % 50) * 60
                start = min(start, now - 600 - view * 3600)
                seconds = int(runtime_seconds * (percent if view == 0 else 100) / 100)
                rows.append(
                    Interaction(userId=user.userId, movieId=mid, interaction_type='click', timestamp=start)
                )
                rows.append(
                    Interaction(
                        userId=user.userId,
                        movieId=mid,
                        interaction_type='watch',
                        watch_duration=seconds,
                        timestamp=min(start + seconds, now - 60),
                    )
                )
            last = today - days_ago * 86400 + hour * 3600 + 3 * 3600
            last = min(last, now - 30)
            if stars:
                rows.append(
                    Interaction(
                        userId=user.userId, movieId=mid, interaction_type='rate', rating=stars, timestamp=last
                    )
                )
            if reaction:
                rows.append(
                    Interaction(userId=user.userId, movieId=mid, interaction_type=reaction, timestamp=last)
                )
        for offset, mid in enumerate(WATCH_LATER):
            rows.append(
                Interaction(
                    userId=user.userId,
                    movieId=mid,
                    interaction_type='watch_later',
                    timestamp=today - (offset + 1) * 86400 + 12 * 3600,
                )
            )
        db.session.add_all(rows)
        db.session.commit()
        return user.userId, len(WATCHED), len(rows)


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    user_id, watched, rows = seed_demo_user()
    print(
        f'Đã tạo tài khoản {USERNAME} / {PASSWORD} (userId={user_id}): '
        f'{watched} phim đã xem, {rows} bản ghi tương tác.'
    )


if __name__ == '__main__':
    main()
