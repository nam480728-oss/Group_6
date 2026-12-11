import os
import re
import secrets
from pathlib import Path

from dotenv import load_dotenv
from flask import Flask
from flask_sqlalchemy import SQLAlchemy
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError

load_dotenv(Path(__file__).resolve().parent.parent / '.env')

db = SQLAlchemy()

DEFAULT_DATABASE_URL = 'mysql+mysqlconnector://root@localhost/movie_rec_db'


def ensure_mysql_database(database_url):
    """Create the MySQL/MariaDB database (utf8mb4) if it does not exist yet.

    db.create_all() only creates tables; on a fresh machine the database itself is
    missing and every request would fail with "Unknown database".
    """
    url = make_url(database_url)
    if not url.drivername.startswith(('mysql', 'mariadb')) or not url.database:
        return
    if not re.fullmatch(r'\w+', url.database):
        raise RuntimeError(f'Tên database không hợp lệ: {url.database!r}')
    # URL.set(database=None) keeps the old value; _replace really drops it.
    engine = create_engine(url._replace(database=None))
    try:
        with engine.connect() as connection:
            connection.execute(
                text(
                    f'CREATE DATABASE IF NOT EXISTS `{url.database}` '
                    'CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci'
                )
            )
    except OperationalError as error:
        raise RuntimeError(
            f'Không kết nối được MySQL tại {url.host or "localhost"}:{url.port or 3306}. '
            'Hãy bật MySQL (ví dụ XAMPP Control Panel → MySQL → Start) và kiểm tra '
            'DATABASE_URL trong file .env.'
        ) from error
    finally:
        engine.dispose()


def create_app(test_config=None):
    app = Flask(__name__)

    app.config['SQLALCHEMY_DATABASE_URI'] = os.getenv('DATABASE_URL', DEFAULT_DATABASE_URL)
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
    # Without SECRET_KEY in .env a random key is used: sessions end when the server restarts.
    app.config['SECRET_KEY'] = os.getenv('SECRET_KEY') or secrets.token_hex(32)
    # JSON APIs + Lax cookies: other sites cannot trigger actions with the user's session.
    app.config['SESSION_COOKIE_SAMESITE'] = 'Lax'
    app.config['SESSION_COOKIE_HTTPONLY'] = True

    if test_config:
        app.config.update(test_config)

    ensure_mysql_database(app.config['SQLALCHEMY_DATABASE_URI'])
    db.init_app(app)
    register_template_helpers(app)

    with app.app_context():
        # Import the models (registers their tables) and the blueprint
        from . import models  # noqa: F401
        from .routes import main

        app.register_blueprint(main)

        db.create_all()

    return app


def register_template_helpers(app):
    from flask import request, url_for

    from . import i18n

    @app.template_filter('poster')
    def poster_src(movie):
        path = getattr(movie, 'poster_url', None)
        if path and path.startswith(('http://', 'https://')):
            return path
        return url_for('static', filename=path or 'img/no-poster.svg')

    app.add_template_filter(i18n.runtime, 'runtime')
    app.add_template_filter(i18n.duration, 'duration')
    app.add_template_filter(i18n.ago, 'ago')
    app.add_template_filter(i18n.timestamp, 'datetime')
    app.add_template_filter(i18n.date, 'date')
    app.add_template_filter(i18n.number, 'number')
    app.add_template_filter(i18n.genre_label, 'genre_label')
    # Globals (not context variables) so that imported macros can use them too.
    app.add_template_global(i18n.gettext, '_')
    app.add_template_global(i18n.current_lang, 'current_lang')

    @app.template_global('lang_next')
    def lang_next():
        return request.full_path.rstrip('?') if request else '/'

    @app.context_processor
    def inject_globals():
        lang = i18n.current_lang()
        return {
            'lang': lang,
            'JS_STRINGS': i18n.js_strings(),
            'show_genre_original': lang == 'vi',
        }
