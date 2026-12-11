"""Load the movie catalog into the database (table `movies`).

Source: data/catalog.csv, built by scripts/build_catalog.py from the TMDB 5000 Movies
dataset (Kaggle): ~600 films, real posters in app/static/posters/, YouTube trailers.
The website's `movieId` is the TMDB id (e.g. 13 = Forrest Gump).

Usage:
    python seed_db.py            # load the movies if the movies table is empty
    python seed_db.py --reset    # DROP EVERY table (movies, accounts, history), recreate
                                 # them with the current schema and load the movies. Then run
                                 # python scripts/seed_demo_user.py for the demo account.
"""

import argparse
import csv
import sys
from datetime import date
from pathlib import Path

from app import create_app, db
from app.models import Movie

CSV_PATH = Path(__file__).resolve().parent / 'data' / 'catalog.csv'


def _int(value):
    return int(float(value)) if value not in (None, '') else None


def _float(value):
    return float(value) if value not in (None, '') else None


def read_movies(path):
    with path.open(encoding='utf-8', newline='') as file:
        rows = list(csv.DictReader(file))
    movies = []
    for row in rows:
        released = row['release_date'].strip()
        movies.append(
            Movie(
                movieId=int(row['movieId']),
                title=row['title'].strip()[:255],
                genres=row['genres'].strip()[:255] or None,
                overview=row['overview'].strip() or None,
                release_date=date.fromisoformat(released) if released else None,
                rating_avg=_float(row['rating']),
                vote_count=_int(row['vote_count']),
                popularity=_float(row['popularity']),
                runtime=_int(row['runtime']),
                tagline=row['tagline'].strip()[:255] or None,
                original_language=row['original_language'][:10] or None,
                director=row['director'][:255] or None,
                cast_members=row['cast'][:500] or None,
                poster_url=row['poster'] or None,
                trailer_youtube_id=row['trailer_youtube_id'] or None,
                trailer_title=row['trailer_title'][:255] or None,
                wikipedia_url=row['wikipedia_url'][:255] or None,
            )
        )
    return movies


def seed(reset=False, csv_path=CSV_PATH, app=None):
    app = app or create_app()
    with app.app_context():
        if reset:
            # Schema changed (new movie columns): drop and recreate every table.
            db.drop_all()
            db.create_all()
            print('Đã xóa và tạo lại toàn bộ bảng.')
        existing = db.session.query(Movie).count()
        if existing:
            print(f'Bảng movies đã có {existing} phim, không nạp thêm. Dùng --reset nếu muốn nạp lại.')
            return existing
        movies = read_movies(csv_path)
        db.session.add_all(movies)
        db.session.commit()
        print(f'Đã nạp {len(movies)} phim vào {db.engine.url.render_as_string(hide_password=True)}')
        return len(movies)


def main():
    # Windows consoles/pipes may default to cp1252, which cannot print Vietnamese.
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--reset', action='store_true', help='drop and recreate every table before loading')
    parser.add_argument('--csv', type=Path, default=CSV_PATH, help='path of the CSV file')
    args = parser.parse_args()
    seed(reset=args.reset, csv_path=args.csv)


if __name__ == '__main__':
    main()
