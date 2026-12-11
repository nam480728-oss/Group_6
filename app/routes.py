import re
import time
from functools import wraps

from flask import (
    Blueprint,
    abort,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)
from sqlalchemy import or_
from werkzeug.security import check_password_hash, generate_password_hash

from ai_engine import recommender as ai

from . import db, i18n
from . import services as svc
from .models import Interaction, Movie, User

main = Blueprint('main', __name__)

USERNAME_PATTERN = re.compile(r'^[A-Za-z0-9_.-]{3,30}$')
PAGE_SIZE = 30
SORTS = {
    'popular': (Movie.popularity.desc(), Movie.movieId),
    'rating': (Movie.rating_avg.desc(), Movie.vote_count.desc()),
    'newest': (Movie.release_date.desc(), Movie.movieId),
    'oldest': (Movie.release_date.asc(), Movie.movieId),
}


LOGIN_WALL = [603, 238, 862, 278, 329, 680, 13, 105, 597]
REGISTER_WALL = [11, 680, 8587, 603, 274, 85, 862, 280, 769]


def poster_wall(ids):
    """Decorative posters for the auth pages (missing ids are skipped)."""
    movies = {m.movieId: m for m in Movie.query.filter(Movie.movieId.in_(ids)).all()}
    return [movies[mid] for mid in ids if mid in movies]


def login_required(view):
    @wraps(view)
    def decorated(*args, **kwargs):
        if 'userId' not in session:
            if request.path.startswith('/api/'):
                return jsonify(status='unauthorized'), 401
            flash('Vui lòng đăng nhập để xem phim!', 'error')
            return redirect(url_for('main.login'))
        return view(*args, **kwargs)

    return decorated


def onboarding_done(view):
    @wraps(view)
    def decorated(*args, **kwargs):
        if svc.has_pending_preferences(session['userId']):
            return redirect(url_for('main.preferences'))
        return view(*args, **kwargs)

    return decorated


def get_available_genres():
    genres = set()
    for (value,) in Movie.query.with_entities(Movie.genres).all():
        if value:
            genres.update(genre.strip() for genre in value.split(',') if genre.strip())
    return sorted(genres, key=str.casefold)


def json_body():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        abort(400)
    return data


# =====================================================================
# VI / EN language (own cookie: survives logout / login)
# =====================================================================
@main.route('/lang/<code>')
def set_language(code):
    if code not in i18n.LANGS:
        abort(404)
    target = request.args.get('next') or ''
    # Only same-site relative paths: never redirect to another host.
    if not target.startswith('/') or target.startswith('//') or '\\' in target:
        target = url_for('main.index')
    response = redirect(target)
    response.set_cookie(i18n.COOKIE, code, max_age=365 * 24 * 3600, samesite='Lax', httponly=True)
    return response


# =====================================================================
# Home: 50 candidates from habits -> a random 10 on every load
# =====================================================================
@main.route('/')
@login_required
@onboarding_done
def index():
    user_id = session['userId']
    movies = svc.catalog()
    by_id = {movie.movieId: movie for movie in movies}
    candidates, weights, stats = svc.build_recommendations(user_id, movies)
    picks = ai.pick_random(candidates)
    session['home_picks'] = [item['movie_id'] for item in picks]  # shown on /taste only

    watched = {mid for mid, item in stats.items() if item['clicks'] or item['watches']}
    trending = sorted(movies, key=lambda m: -(m.popularity or 0))[:14]
    preferred = svc.get_user_preferences(user_id)
    top_genres = svc.taste_genres(weights, by_id, preferred)
    favourite_genre = top_genres[0][0] if top_genres else None
    genre_shelf = []
    if favourite_genre:
        genre_shelf = sorted(
            (m for m in movies if favourite_genre in m.genre_list and m.movieId not in watched),
            key=lambda m: (-(m.rating_avg or 0), m.movieId),
        )[:14]
    return render_template(
        'index.html',
        picks=[
            dict(item, movie=by_id[item['movie_id']], because=by_id.get(item['because_movie_id']))
            for item in picks
        ],
        hero=by_id[picks[0]['movie_id']] if picks else (trending[0] if trending else None),
        continue_items=svc.continue_watching(user_id),
        trending=trending,
        favourite_genre=favourite_genre,
        genre_shelf=genre_shelf,
        genres=get_available_genres(),
        has_history=bool(weights),
        preferred_genres=preferred,
    )


# =====================================================================
# Movie page
# =====================================================================
@main.route('/movie/<int:movieId>')
@login_required
@onboarding_done
def movie_detail(movieId):
    movie = db.get_or_404(Movie, movieId)
    user_id = session['userId']
    db.session.add(Interaction(userId=user_id, movieId=movieId, interaction_type='click'))
    db.session.commit()
    stats = svc.movie_stats(Interaction.query.filter_by(userId=user_id, movieId=movieId).all()).get(
        movieId, {}
    )
    movies = svc.catalog()
    by_id = {m.movieId: m for m in movies}
    related = [
        dict(item, movie=by_id[item['movie_id']]) for item in ai.similar_movies(movies, movieId, limit=12)
    ]
    if movie.trailer_youtube_id:
        video_id, video_label, is_trailer = movie.trailer_youtube_id, movie.trailer_title or 'Trailer', True
    else:
        video_id, video_label = svc.demo_video_for(movie)
        is_trailer = False
    return render_template(
        'movie_detail.html',
        movie=movie,
        related=related,
        stats=stats,
        video_id=video_id,
        video_label=video_label,
        is_trailer=is_trailer,
    )


# =====================================================================
# API: watch time tracking + like / star rating / watch later
# =====================================================================
@main.route('/api/watch', methods=['POST'])
@login_required
def watch_start():
    movie_id = json_body().get('movieId')
    if not isinstance(movie_id, int) or db.session.get(Movie, movie_id) is None:
        return jsonify(status='invalid movie'), 400
    watch = Interaction(
        userId=session['userId'], movieId=movie_id, interaction_type='watch', watch_duration=0
    )
    db.session.add(watch)
    db.session.commit()
    return jsonify(status='success', watchId=watch.id)


@main.route('/api/watch/<int:watch_id>', methods=['POST'])
@login_required
def watch_progress(watch_id):
    """Seconds actually played in this viewing session (monotonic, capped)."""
    seconds = json_body().get('seconds')
    watch = db.session.get(Interaction, watch_id)
    if watch is None or watch.userId != session['userId'] or watch.interaction_type != 'watch':
        return jsonify(status='not found'), 404
    if not isinstance(seconds, (int, float)) or seconds < 0:
        return jsonify(status='invalid seconds'), 400
    movie = db.session.get(Movie, watch.movieId)
    cap = (movie.runtime or 240) * 60 + 600
    watch.watch_duration = max(watch.watch_duration or 0, min(int(seconds), cap))
    watch.timestamp = int(time.time())
    db.session.commit()
    return jsonify(status='success', seconds=watch.watch_duration)


@main.route('/api/movie/<int:movieId>/reaction', methods=['POST'])
@login_required
def set_reaction(movieId):
    db.get_or_404(Movie, movieId)
    value = json_body().get('value')
    if value not in ('like', 'dislike', 'none'):
        return jsonify(status='invalid value'), 400
    Interaction.query.filter(
        Interaction.userId == session['userId'],
        Interaction.movieId == movieId,
        Interaction.interaction_type.in_(svc.REACTION_TYPES),
    ).delete()
    if value != 'none':
        svc.set_single(session['userId'], movieId, value)
    db.session.commit()
    return jsonify(status='success', reaction=None if value == 'none' else value)


@main.route('/api/movie/<int:movieId>/rating', methods=['POST'])
@login_required
def set_rating(movieId):
    db.get_or_404(Movie, movieId)
    stars = json_body().get('stars')
    if not isinstance(stars, int) or not 0 <= stars <= 5:
        return jsonify(status='invalid stars'), 400
    Interaction.query.filter_by(userId=session['userId'], movieId=movieId, interaction_type='rate').delete()
    if stars:
        svc.set_single(session['userId'], movieId, 'rate', rating=stars)
    db.session.commit()
    return jsonify(status='success', stars=stars)


@main.route('/api/movie/<int:movieId>/watch-later', methods=['POST'])
@login_required
def set_watch_later(movieId):
    db.get_or_404(Movie, movieId)
    saved = json_body().get('saved')
    if not isinstance(saved, bool):
        return jsonify(status='invalid saved'), 400
    Interaction.query.filter_by(
        userId=session['userId'], movieId=movieId, interaction_type='watch_later'
    ).delete()
    if saved:
        svc.set_single(session['userId'], movieId, 'watch_later')
    db.session.commit()
    return jsonify(status='success', saved=saved)


# =====================================================================
# Search / Explore
# =====================================================================
def filtered_movies(query, genre, decade, sort):
    movies = Movie.query
    if query:
        pattern = f'%{query}%'
        movies = movies.filter(
            or_(Movie.title.ilike(pattern), Movie.director.ilike(pattern), Movie.cast_members.ilike(pattern))
        )
    if genre:
        movies = movies.filter(Movie.genres.ilike(f'%{genre}%'))
    if decade and decade.isdigit():
        start = int(decade)
        movies = movies.filter(
            Movie.release_date >= f'{start}-01-01', Movie.release_date <= f'{start + 9}-12-31'
        )
    return movies.order_by(*SORTS.get(sort, SORTS['popular']))


@main.route('/search')
@login_required
@onboarding_done
def search():
    query = request.args.get('q', '').strip()[:100]
    genre = request.args.get('genre', '')
    decade = request.args.get('decade', '')
    sort = request.args.get('sort', 'popular')
    movies = (
        filtered_movies(query, genre, decade, sort).limit(120).all() if (query or genre or decade) else []
    )
    return render_template(
        'search_results.html',
        movies=movies,
        query=query,
        genre=genre,
        decade=decade,
        sort=sort,
        genres=get_available_genres(),
    )


@main.route('/explore')
@login_required
@onboarding_done
def explore():
    genre = request.args.get('genre', '')
    sort = request.args.get('sort', 'popular')
    page = max(1, request.args.get('page', 1, type=int))
    pagination = filtered_movies('', genre, '', sort).paginate(page=page, per_page=PAGE_SIZE, error_out=False)
    return render_template(
        'explore.html', pagination=pagination, genre=genre, sort=sort, genres=get_available_genres()
    )


# =====================================================================
# History / Library / Taste profile
# =====================================================================
@main.route('/history')
@login_required
@onboarding_done
def history():
    items = svc.history_items(session['userId'])
    total_seconds = sum(item['seconds'] for item in items)
    return render_template(
        'history.html', groups=svc.group_by_day(items), total_movies=len(items), total_seconds=total_seconds
    )


@main.route('/history/remove/<int:movieId>', methods=['POST'])
@login_required
def history_remove(movieId):
    Interaction.query.filter(
        Interaction.userId == session['userId'],
        Interaction.movieId == movieId,
        Interaction.interaction_type.in_(svc.VIEW_TYPES),
    ).delete()
    db.session.commit()
    flash('Đã xóa phim khỏi lịch sử xem.', 'success')
    return redirect(url_for('main.history'))


@main.route('/history/clear', methods=['POST'])
@login_required
def history_clear():
    Interaction.query.filter(
        Interaction.userId == session['userId'], Interaction.interaction_type.in_(svc.VIEW_TYPES)
    ).delete()
    db.session.commit()
    flash('Đã xóa toàn bộ lịch sử xem.', 'success')
    return redirect(url_for('main.history'))


@main.route('/library')
@login_required
@onboarding_done
def library():
    stats = svc.movie_stats(svc.user_interactions(session['userId']))
    liked_ids = [mid for mid, item in stats.items() if item['reaction'] == 'like']
    later_ids = [mid for mid, item in stats.items() if item['watch_later']]
    by_id = (
        {m.movieId: m for m in Movie.query.filter(Movie.movieId.in_(liked_ids + later_ids)).all()}
        if liked_ids or later_ids
        else {}
    )
    return render_template(
        'library.html',
        liked=[by_id[mid] for mid in liked_ids if mid in by_id],
        watch_later=[by_id[mid] for mid in later_ids if mid in by_id],
    )


@main.route('/taste')
@login_required
@onboarding_done
def taste():
    user_id = session['userId']
    movies = svc.catalog()
    by_id = {m.movieId: m for m in movies}
    candidates, weights, stats = svc.build_recommendations(user_id, movies)
    preferred = svc.get_user_preferences(user_id)
    shown = set(session.get('home_picks', []))
    seeds = sorted(
        ((by_id[mid], weight, stats.get(mid, {})) for mid, weight in weights.items() if mid in by_id),
        key=lambda item: -item[1],
    )
    return render_template(
        'taste.html',
        status=ai.get_model_status(movies),
        genres=svc.taste_genres(weights, by_id, preferred)[:10],
        preferred=preferred,
        seeds=seeds,
        candidates=[
            dict(
                item,
                movie=by_id[item['movie_id']],
                because=by_id.get(item['because_movie_id']),
                shown=item['movie_id'] in shown,
            )
            for item in candidates
        ],
        excluded_count=sum(
            1 for item in stats.values() if item['clicks'] or item['watches'] or item['reaction'] == 'dislike'
        ),
    )


# =====================================================================
# Account
# =====================================================================
@main.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = (request.form.get('username') or '').strip()
        password = request.form.get('password') or ''
        if not USERNAME_PATTERN.match(username):
            flash('Tên đăng nhập 3–30 ký tự, chỉ gồm chữ, số và . _ -', 'error')
        elif len(password) < 6:
            flash('Mật khẩu cần ít nhất 6 ký tự.', 'error')
        elif User.query.filter_by(username=username).first():
            flash('Tên đăng nhập đã tồn tại!', 'error')
        else:
            user = User(username=username, password_hash=generate_password_hash(password))
            db.session.add(user)
            db.session.commit()
            db.session.add(Interaction(userId=user.userId, interaction_type='onboarding_pending'))
            db.session.commit()
            flash('Đăng ký thành công! Hãy đăng nhập.', 'success')
            return redirect(url_for('main.login'))
        return render_template('register.html', username=username, wall=poster_wall(REGISTER_WALL)), 400
    return render_template('register.html', wall=poster_wall(REGISTER_WALL))


@main.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = (request.form.get('username') or '').strip()
        password = request.form.get('password') or ''
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password_hash, password):
            session.clear()
            session['userId'] = user.userId
            session['username'] = user.username
            if svc.has_pending_preferences(user.userId):
                return redirect(url_for('main.preferences'))
            return redirect(url_for('main.index'))
        flash('Sai tên đăng nhập hoặc mật khẩu!', 'error')
        return render_template('login.html', username=username, wall=poster_wall(LOGIN_WALL)), 401
    return render_template('login.html', wall=poster_wall(LOGIN_WALL))


@main.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('main.login'))


@main.route('/preferences', methods=['GET', 'POST'])
@login_required
def preferences():
    available = get_available_genres()
    user_id = session['userId']
    if request.method == 'POST':
        skipping = request.form.get('action') == 'skip'
        valid = {genre.casefold(): genre for genre in available}
        chosen = (
            []
            if skipping
            else [
                valid[g.casefold()]
                for g in dict.fromkeys(request.form.getlist('genres'))
                if g.casefold() in valid
            ]
        )
        if not chosen and not skipping:
            flash('Chọn ít nhất một thể loại hoặc nhấn Bỏ qua để tiếp tục.', 'error')
            return render_template(
                'preferences.html', genres=available, selected_genres=svc.get_user_preferences(user_id)
            )
        Interaction.query.filter_by(userId=user_id, interaction_type='onboarding_pending').delete()
        Interaction.query.filter(
            Interaction.userId == user_id, Interaction.interaction_type.like('preference:%')
        ).delete()
        for genre in chosen:
            db.session.add(Interaction(userId=user_id, interaction_type=f'preference:{genre}'))
        db.session.commit()
        return redirect(url_for('main.index'))
    return render_template(
        'preferences.html', genres=available, selected_genres=svc.get_user_preferences(user_id)
    )


# =====================================================================
# Debug pages for the demo (only when app.debug)
# =====================================================================
@main.route('/debug/session')
@login_required
def debug_session():
    if not current_app.debug:
        abort(404)
    response = jsonify(
        storage='signed_browser_cookie',
        cookie_name=current_app.config['SESSION_COOKIE_NAME'],
        session=dict(session),
    )
    response.headers['Cache-Control'] = 'no-store'
    return response


@main.route('/debug/recommender')
@login_required
def debug_recommender():
    if not current_app.debug:
        abort(404)
    movies = svc.catalog()
    titles = {m.movieId: m.title for m in movies}
    candidates, weights, stats = svc.build_recommendations(session['userId'], movies)
    picks = ai.pick_random(candidates)
    response = jsonify(
        **ai.get_model_status(movies),
        preferred_genres=svc.get_user_preferences(session['userId']),
        history_movie_count=len(weights),
        excluded_movie_ids=sorted(
            mid
            for mid, item in stats.items()
            if item['clicks'] or item['watches'] or item['reaction'] == 'dislike'
        ),
        candidate_count=len(candidates),
        candidates=[
            dict(item, title=titles[item['movie_id']], because_title=titles.get(item['because_movie_id']))
            for item in candidates
        ],
        recommendation_count=len(picks),
        recommendations=[dict(item, title=titles[item['movie_id']]) for item in picks],
    )
    response.headers['Cache-Control'] = 'no-store'
    return response
