import time

from . import db


class Movie(db.Model):
    __tablename__ = 'movies'
    movieId = db.Column(db.Integer, primary_key=True)  # = TMDB id (13 = Forrest Gump)
    title = db.Column(db.String(255), nullable=False)
    genres = db.Column(db.String(255))  # "Action, Drama"
    overview = db.Column(db.Text)
    release_date = db.Column(db.Date)
    rating_avg = db.Column(db.Float)  # TMDB vote average, 0-10
    vote_count = db.Column(db.Integer)
    popularity = db.Column(db.Float)
    runtime = db.Column(db.Integer)  # minutes
    tagline = db.Column(db.String(255))
    original_language = db.Column(db.String(10))
    director = db.Column(db.String(255))
    cast_members = db.Column(db.String(500))  # top 5, comma separated
    # Relative to app/static (e.g. "posters/13.jpg") or an absolute URL.
    poster_url = db.Column(db.String(255))
    trailer_youtube_id = db.Column(db.String(20))
    trailer_title = db.Column(db.String(255))
    wikipedia_url = db.Column(db.String(255))

    @property
    def genre_list(self):
        return [genre.strip() for genre in (self.genres or '').split(',') if genre.strip()]

    @property
    def cast_list(self):
        return [name.strip() for name in (self.cast_members or '').split(',') if name.strip()]

    @property
    def year(self):
        return self.release_date.year if self.release_date else None


class User(db.Model):
    __tablename__ = 'users'
    userId = db.Column(db.Integer, primary_key=True, autoincrement=True)
    username = db.Column(db.String(50), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)


class Interaction(db.Model):
    """One table for every user signal.

    interaction_type:
      click               opening a movie page (one row per visit)
      watch               one viewing session; watch_duration = seconds actually played
      like / dislike      at most one of them per user+movie
      rate                rating = 1..5 stars, one row per user+movie
      watch_later         saved for later, one row per user+movie
      preference:<Genre>  genre chosen during onboarding
      onboarding_pending  new account that has not chosen genres yet
    """

    __tablename__ = 'interactions'
    __table_args__ = (db.Index('ix_interactions_user_type', 'userId', 'interaction_type'),)
    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    userId = db.Column(db.Integer, db.ForeignKey('users.userId'))
    movieId = db.Column(db.Integer, db.ForeignKey('movies.movieId'))
    rating = db.Column(db.Float, nullable=True)
    timestamp = db.Column(db.BigInteger, default=lambda: int(time.time()))
    interaction_type = db.Column(db.String(50))
    watch_duration = db.Column(db.Integer, default=0)
