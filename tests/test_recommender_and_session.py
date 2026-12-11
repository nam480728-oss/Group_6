import io
import random
import re
import sys
import time
import unittest
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
from werkzeug.security import generate_password_hash

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ai_engine import recommender as ai  # noqa: E402
from app import create_app, db  # noqa: E402
from app.models import Interaction, Movie, User  # noqa: E402

TEST_CONFIG = {
    'TESTING': True,
    'DEBUG': True,
    'SECRET_KEY': 'test-only',
    'I18N_STRICT': True,
    'SQLALCHEMY_DATABASE_URI': 'sqlite:///:memory:',
}
# Letters that only Vietnamese uses (ă â đ ê ô ơ ư + all tone-marked vowels) and two very common words.
VIETNAMESE = re.compile(r'[ăâđêôơưĂÂĐÊÔƠƯ\u1EA0-\u1EF9]|\b(phim|xem)\b', re.IGNORECASE)


def vietnamese_left(html):
    """Vietnamese fragments in a page (whole document: text, attributes, inline JSON)."""
    return sorted({html[max(0, m.start() - 30) : m.end() + 30] for m in VIETNAMESE.finditer(html)})


class ArtifactTests(unittest.TestCase):
    def test_every_inference_tensor_matches_h5(self):
        self.assertTrue(ai.model_loaded, ai.load_error)
        count = 0
        with h5py.File(ai.weights_path, 'r') as weights:
            for layer_name, (group, size) in ai.WEIGHT_GROUPS.items():
                actual = getattr(ai.model, layer_name).get_weights()
                self.assertEqual(len(actual), size)
                for index, value in enumerate(actual):
                    np.testing.assert_array_equal(value, weights[f'{group}/vars/{index}'][:])
                    count += 1
        self.assertEqual(count, len(ai.model.weights))
        self.assertEqual(count, 22)

    def test_full_network_predicts_for_training_user(self):
        results = ai.get_recommend_movie_ids(1)
        self.assertEqual(len(set(results)), 10)
        self.assertEqual(results, ai.get_recommend_movie_ids(1))

    def test_equal_numeric_ids_do_not_override_title_and_year(self):
        catalog = [
            SimpleNamespace(movieId=13, title='Forrest Gump', release_date=date(1994, 6, 7)),
            SimpleNamespace(movieId=238, title='The Godfather', release_date=date(1972, 1, 1)),
            SimpleNamespace(movieId=356, title='Unknown movie', release_date=None),
            SimpleNamespace(movieId=999, title='Forrest Gump', release_date=date(2025, 1, 1)),
        ]
        mapping = ai.map_catalog_movies(catalog)
        self.assertEqual(ai.movie_map[mapping[13]]['movie_id'], 356)
        self.assertEqual(ai.movie_map[mapping[238]]['movie_id'], 858)
        self.assertNotIn(356, mapping)
        self.assertNotIn(999, mapping)

    def test_alternative_titles_match_with_year(self):
        catalog = [
            SimpleNamespace(movieId=11, title='Star Wars', release_date=date(1977, 5, 25)),
            SimpleNamespace(movieId=1891, title='The Empire Strikes Back', release_date=date(1980, 5, 20)),
            SimpleNamespace(movieId=807, title='Se7en', release_date=date(1995, 9, 22)),
            SimpleNamespace(movieId=5, title='Star Wars', release_date=date(2030, 1, 1)),
        ]
        mapping = ai.map_catalog_movies(catalog)
        self.assertIn('Episode IV', ai.movie_map[mapping[11]]['title'])
        self.assertIn('Episode V', ai.movie_map[mapping[1891]]['title'])
        self.assertTrue(ai.movie_map[mapping[807]]['title'].startswith('Seven'))
        self.assertNotIn(5, mapping)

    def test_ambiguous_titles_are_not_matched(self):
        movie = SimpleNamespace(movieId=1, title='Example', release_date=None)
        with patch.object(ai, 'movie_map', {0: {'title': 'Example (1990)'}, 1: {'title': 'Example (2000)'}}):
            self.assertEqual(ai.map_catalog_movies([movie]), {})

    def test_pick_random_is_a_sample_of_the_candidates(self):
        candidates = [{'movie_id': i} for i in range(50)]
        picks = ai.pick_random(candidates, rng=random.Random(1))
        self.assertEqual(len(picks), 10)
        self.assertEqual(len({p['movie_id'] for p in picks}), 10)
        self.assertNotEqual(picks, ai.pick_random(candidates, rng=random.Random(2)))
        self.assertEqual(len(ai.pick_random(candidates[:4])), 4)


def make_movie(movie_id, title, year, genres, rating=7.0, popularity=10.0, runtime=120):
    return Movie(
        movieId=movie_id,
        title=title,
        release_date=date(year, 1, 1) if year else None,
        genres=genres,
        rating_avg=rating,
        popularity=popularity,
        runtime=runtime,
    )


class WebsiteTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app(dict(TEST_CONFIG))
        self.context = self.app.app_context()
        self.context.push()
        db.session.add(User(userId=90000, username='tester', password_hash=generate_password_hash('secret1')))
        db.session.add_all(
            [
                make_movie(13, 'Forrest Gump', 1994, 'Comedy, Drama, Romance', 8.2, 50),
                make_movie(278, 'The Shawshank Redemption', 1994, 'Drama, Crime', 8.5, 60),
                make_movie(238, 'The Godfather', 1972, 'Drama, Crime', 8.4, 55),
                make_movie(603, 'The Matrix', 1999, 'Action, Science Fiction', 7.9, 90),
                make_movie(
                    280, 'Terminator 2: Judgment Day', 1991, 'Action, Thriller, Science Fiction', 7.7, 70
                ),
                make_movie(862, 'Toy Story', 1995, 'Animation, Comedy, Family', 7.7, 40),
                make_movie(680, 'Pulp Fiction', 1994, 'Thriller, Crime', 8.3, 80),
                make_movie(99999, 'Unseen training title', 2020, 'Drama', 7.0, 5),
            ]
        )
        db.session.commit()
        self.client = self.app.test_client()
        self.login()

    def tearDown(self):
        db.session.remove()
        db.drop_all()
        self.context.pop()

    def login(self, user_id=90000, username='tester'):
        with self.client.session_transaction() as session:
            session['userId'] = user_id
            session['username'] = username

    def debug(self):
        return self.client.get('/debug/recommender').get_json()

    def add_filler(self, count=70, genres='Drama'):
        db.session.add_all(
            [make_movie(1000 + i, f'Catalog movie {i}', 2010, genres, 6.0, 1) for i in range(count)]
        )
        db.session.commit()

    # --- Recommendation logic ---
    def test_skip_without_history_uses_popularity(self):
        data = self.debug()
        self.assertEqual([c['movie_id'] for c in data['candidates']][:3], [603, 680, 280])
        self.assertTrue(all(c['source'] == 'popularity' for c in data['candidates']))
        self.assertEqual(data['website_strategy'], 'habit_candidates_50_then_random_10')

    def test_preferences_seed_the_model_before_any_click(self):
        self.client.post('/preferences', data={'genres': ['Crime'], 'action': 'save'})
        data = self.debug()
        self.assertEqual(data['preferred_genres'], ['Crime'])
        self.assertEqual(data['candidates'][0]['source'], 'trained_movie_embedding')
        self.assertIn(data['candidates'][0]['movie_id'], {238, 278, 680})
        self.assertEqual(data['candidates'][0]['because_genre'], 'Crime')

    def test_home_shows_10_random_movies_out_of_50(self):
        self.add_filler()
        self.client.post('/preferences', data={'genres': ['Drama'], 'action': 'save'})
        seen = set()
        for _ in range(6):
            data = self.debug()
            self.assertEqual(data['candidate_count'], 50)
            self.assertEqual(data['recommendation_count'], 10)
            picks = [r['movie_id'] for r in data['recommendations']]
            self.assertEqual(len(set(picks)), 10)
            self.assertTrue(set(picks) <= {c['movie_id'] for c in data['candidates']})
            seen.add(tuple(sorted(picks)))
        self.assertGreater(len(seen), 1, 'mỗi lần tải phải có thể ra 10 phim khác nhau')
        page = self.client.get('/').get_data(as_text=True)
        self.assertIn('Đề xuất cho bạn', page)
        with self.client.session_transaction() as session:
            self.assertEqual(len(session['home_picks']), 10)
            self.assertNotIn('recent_clicks', session)

    def test_watched_and_disliked_movies_are_never_recommended(self):
        self.assertEqual(self.client.get('/movie/603').status_code, 200)
        self.client.post('/api/movie/238/reaction', json={'value': 'dislike'})
        data = self.debug()
        ids = {c['movie_id'] for c in data['candidates']}
        self.assertNotIn(603, ids)
        self.assertNotIn(238, ids)
        self.assertEqual(data['excluded_movie_ids'], [238, 603])
        self.assertEqual(data['history_movie_count'], 1)
        learned = [c for c in data['candidates'] if c['source'] == 'trained_movie_embedding']
        self.assertTrue(learned)
        self.assertTrue(all(c['because_movie_id'] == 603 for c in learned))

    def test_likes_and_ratings_shape_the_profile(self):
        self.client.get('/movie/603')
        self.client.get('/movie/862')
        before = self.debug()
        self.client.post('/api/movie/862/rating', json={'stars': 1})
        after = self.debug()
        self.assertEqual(before['history_movie_count'], 2)
        self.assertEqual(after['history_movie_count'], 1, '1 sao: phim không còn trong hồ sơ gu')

    def test_similar_movies_use_learned_embeddings(self):
        movies = Movie.query.all()
        related = ai.similar_movies(movies, 603, limit=5)
        self.assertNotIn(603, [r['movie_id'] for r in related])
        self.assertEqual(related[0]['source'], 'trained_movie_embedding')
        with patch.object(ai, 'model_loaded', False):
            fallback = ai.similar_movies(movies, 603, limit=5)
            self.assertTrue(all(r['source'] == 'genres' for r in fallback))
            self.assertEqual(fallback[0]['movie_id'], 280)  # same Action + Science Fiction genres
        page = self.client.get('/movie/603').get_data(as_text=True)
        self.assertIn('Phim liên quan', page)

    def test_model_unavailable_falls_back_to_genres(self):
        self.client.get('/movie/603')
        with patch.object(ai, 'model_loaded', False):
            data = self.debug()
            self.assertFalse(data['model_loaded'])
            self.assertTrue(data['candidates'])
            self.assertTrue(all(c['source'] != 'trained_movie_embedding' for c in data['candidates']))
            self.assertEqual(self.client.get('/').status_code, 200)

    # --- Watch time tracking + interactions ---
    def test_watch_tracking_is_monotonic_capped_and_owned(self):
        watch_id = self.client.post('/api/watch', json={'movieId': 603}).get_json()['watchId']
        self.assertEqual(
            self.client.post(f'/api/watch/{watch_id}', json={'seconds': 120}).get_json()['seconds'], 120
        )
        self.assertEqual(
            self.client.post(f'/api/watch/{watch_id}', json={'seconds': 60}).get_json()['seconds'], 120
        )
        capped = self.client.post(f'/api/watch/{watch_id}', json={'seconds': 10**7}).get_json()['seconds']
        self.assertEqual(capped, 120 * 60 + 600)
        self.assertEqual(self.client.post(f'/api/watch/{watch_id}', json={'seconds': -5}).status_code, 400)
        self.assertEqual(self.client.post('/api/watch', json={'movieId': 123456}).status_code, 400)
        self.assertEqual(self.client.post('/api/watch', data='x').status_code, 400)
        db.session.add(User(userId=90001, username='other', password_hash='x'))
        db.session.commit()
        self.login(90001, 'other')
        self.assertEqual(self.client.post(f'/api/watch/{watch_id}', json={'seconds': 999}).status_code, 404)

    def test_reaction_rating_and_watch_later(self):
        self.assertEqual(
            self.client.post('/api/movie/603/reaction', json={'value': 'like'}).get_json()['reaction'], 'like'
        )
        self.client.post('/api/movie/603/reaction', json={'value': 'dislike'})
        rows = Interaction.query.filter(
            Interaction.userId == 90000,
            Interaction.movieId == 603,
            Interaction.interaction_type.in_(['like', 'dislike']),
        ).all()
        self.assertEqual([r.interaction_type for r in rows], ['dislike'])
        self.client.post('/api/movie/603/reaction', json={'value': 'like'})
        self.assertEqual(self.client.post('/api/movie/603/rating', json={'stars': 4}).get_json()['stars'], 4)
        self.assertEqual(self.client.post('/api/movie/603/rating', json={'stars': 9}).status_code, 400)
        self.client.post('/api/movie/862/watch-later', json={'saved': True})
        page = self.client.get('/library').get_data(as_text=True)
        self.assertIn('The Matrix', page)
        self.assertIn('Toy Story', page)
        self.assertEqual(self.client.post('/api/movie/603/reaction', json={'value': 'love'}).status_code, 400)
        self.assertEqual(
            self.app.test_client().post('/api/movie/603/reaction', json={'value': 'like'}).status_code, 401
        )

    def test_history_page_details_and_removal(self):
        self.client.get('/movie/680')
        self.client.get('/movie/680')
        watch_id = self.client.post('/api/watch', json={'movieId': 680}).get_json()['watchId']
        self.client.post(f'/api/watch/{watch_id}', json={'seconds': 3600})
        self.client.post('/api/movie/680/rating', json={'stars': 5})
        page = self.client.get('/history').get_data(as_text=True)
        self.assertIn('Pulp Fiction', page)
        self.assertIn('Hôm nay', page)
        self.assertIn('Đã xem 50%', page)
        self.assertIn('2 lần xem', page)
        self.assertIn('Bạn chấm 5/5', page)
        self.client.post('/history/remove/680')
        self.assertNotIn('Pulp Fiction', self.client.get('/history').get_data(as_text=True))

    # --- Accounts ---
    def test_registration_validation_login_and_onboarding(self):
        self.client.get('/logout')
        self.assertEqual(
            self.client.post('/register', data={'username': 'ab', 'password': '123456'}).status_code, 400
        )
        self.assertEqual(
            self.client.post('/register', data={'username': 'newuser', 'password': '123'}).status_code, 400
        )
        response = self.client.post('/register', data={'username': 'newuser', 'password': '123456'})
        self.assertTrue(response.location.endswith('/login'))
        self.assertEqual(
            self.client.post('/login', data={'username': 'newuser', 'password': 'wrong1'}).status_code, 401
        )
        response = self.client.post('/login', data={'username': 'newuser', 'password': '123456'})
        self.assertTrue(response.location.endswith('/preferences'))
        self.assertTrue(self.client.get('/').location.endswith('/preferences'))
        self.client.post('/preferences', data={'action': 'save', 'genres': ['Drama']})
        self.assertEqual(self.client.get('/').status_code, 200)

    def test_skip_and_empty_preferences(self):
        db.session.add(Interaction(userId=90000, interaction_type='onboarding_pending'))
        db.session.commit()
        response = self.client.post('/preferences', data={'action': 'save', 'genres': ['not-a-genre']})
        self.assertEqual(response.status_code, 200)
        self.assertIn('Bỏ qua', response.get_data(as_text=True))
        self.client.post('/preferences', data={'genres': ['Crime'], 'action': 'skip'})
        self.assertIsNone(
            Interaction.query.filter_by(userId=90000, interaction_type='onboarding_pending').first()
        )
        self.assertEqual(self.debug()['preferred_genres'], [])

    def test_every_page_renders(self):
        self.client.get('/movie/862')
        for path in [
            '/',
            '/movie/603',
            '/movie/99999',
            '/explore',
            '/explore?genre=Drama&sort=rating&page=1',
            '/search?q=matrix',
            '/search?q=&genre=Crime&decade=1990&sort=newest',
            '/search',
            '/history',
            '/library',
            '/taste',
            '/preferences',
            '/login',
            '/register',
        ]:
            self.assertEqual(self.client.get(path).status_code, 200, path)
        self.assertEqual(self.client.get('/movie/123456789').status_code, 404)
        self.assertIn('The Matrix', self.client.get('/search?q=matrix').get_data(as_text=True))

    def test_demo_endpoints_require_login_and_debug(self):
        for path in ['/debug/session', '/debug/recommender']:
            self.assertEqual(self.app.test_client().get(path).status_code, 302)
            self.app.debug = False
            self.assertEqual(self.client.get(path).status_code, 404)
            self.app.debug = True

    def test_logout_and_login_clear_the_session(self):
        self.client.get('/logout')
        with self.client.session_transaction() as session:
            self.assertNotIn('userId', session)
        response = self.client.post('/login', data={'username': 'tester', 'password': 'secret1'})
        self.assertTrue(response.location.endswith('/'))


class DemoDataTests(unittest.TestCase):
    """The real catalog (data/catalog.csv) + the namtest demo account."""

    @classmethod
    def setUpClass(cls):
        import seed_db
        from scripts.seed_demo_user import seed_demo_user

        cls.app = create_app(dict(TEST_CONFIG))
        with redirect_stdout(io.StringIO()):
            cls.movie_count = seed_db.seed(app=cls.app)
        cls.user_id, cls.watched, _ = seed_demo_user(app=cls.app)

    @classmethod
    def tearDownClass(cls):
        with cls.app.app_context():
            db.session.remove()
            db.drop_all()

    def setUp(self):
        self.client = self.app.test_client()
        response = self.client.post('/login', data={'username': 'namtest', 'password': '123456'})
        self.assertTrue(response.location.endswith('/'), 'namtest đăng nhập thẳng vào trang chủ')

    def test_catalog_has_posters_and_model_coverage(self):
        self.assertGreaterEqual(self.movie_count, 550)
        with self.app.app_context():
            movies = Movie.query.all()
            status = ai.get_model_status(movies)
            self.assertGreaterEqual(status['matched_catalog_movies'] / len(movies), 0.75)
            for movie in movies:
                self.assertTrue(movie.poster_url, movie.title)
                self.assertTrue((ROOT / 'app' / 'static' / movie.poster_url).exists(), movie.poster_url)

    def test_demo_user_sees_model_recommendations_immediately(self):
        page = self.client.get('/').get_data(as_text=True)
        self.assertIn('Đề xuất cho bạn', page)
        self.assertIn('Vì bạn đã xem', page)
        self.assertIn('Tiếp tục xem', page)
        data = self.client.get('/debug/recommender').get_json()
        self.assertEqual(data['candidate_count'], 50)
        self.assertEqual(data['recommendation_count'], 10)
        # Titanic (disliked) and Men in Black (2 stars) stay out of the taste profile.
        self.assertEqual(data['history_movie_count'], self.watched - 2)
        watched = set(data['excluded_movie_ids'])
        self.assertEqual(len(watched), self.watched)
        self.assertFalse(watched & {c['movie_id'] for c in data['candidates']})
        learned = [c for c in data['candidates'] if c['source'] == 'trained_movie_embedding']
        self.assertGreaterEqual(len(learned), 45)
        self.assertTrue(all(c['because_movie_id'] in watched for c in learned))

    def test_demo_user_history_and_taste_pages(self):
        history = self.client.get('/history').get_data(as_text=True)
        for text in [
            'The Matrix',
            'Pulp Fiction',
            'Hôm nay',
            'Đã xem hết',
            'Bạn chấm 5/5',
            'Không thích',
            '3 lần xem',
        ]:
            self.assertIn(text, history)
        taste = self.client.get('/taste').get_data(as_text=True)
        self.assertIn('50 phim gợi ý dài hạn', taste)
        self.assertIn('Khoa học viễn tưởng', taste)
        library = self.client.get('/library').get_data(as_text=True)
        self.assertIn('The Shining', library)

    def test_demo_seed_is_repeatable(self):
        from scripts.seed_demo_user import seed_demo_user

        user_id, watched, rows = seed_demo_user(app=self.app, now=time.time())
        with self.app.app_context():
            self.assertEqual(User.query.filter_by(username='namtest').count(), 1)
            self.assertEqual(Interaction.query.filter_by(userId=user_id).count(), rows)
        type(self).user_id = user_id

    # --- VI / EN language -------------------------------------------------
    def switch(self, code, next_path='/'):
        response = self.client.get(f'/lang/{code}?next={next_path}')
        self.assertEqual(response.status_code, 302)
        return response

    def test_english_mode_is_100_percent_english(self):
        self.assertTrue(self.switch('en', '/history').location.endswith('/history'))
        # 603 + 13 are already in namtest's history, so visiting them changes no counts.
        pages = [
            '/',
            '/movie/603',
            '/movie/13',
            '/history',
            '/taste',
            '/library',
            '/preferences',
            '/explore',
            '/explore?genre=Science%20Fiction&page=2',
            '/search?q=nolan',
            '/search?q=zzzz-nothing',
            '/search',
        ]
        for path in pages:
            response = self.client.get(path)
            html = response.get_data(as_text=True)
            self.assertEqual(response.status_code, 200, path)
            self.assertIn('<html lang="en">', html, path)
            self.assertEqual(vietnamese_left(html), [], path)
        home = self.client.get('/').get_data(as_text=True)
        for text in ['Recommended for you', 'Because you watched', 'Continue watching', 'Trending']:
            self.assertIn(text, home)
        history = self.client.get('/history').get_data(as_text=True)
        for text in ['Today', 'Finished', 'You rated 5/5', 'Dislike', '3 views', ' hr ']:
            self.assertIn(text, history)
        self.assertIn('Science Fiction', self.client.get('/taste').get_data(as_text=True))

        # The language stays after logout, on the login page and in flash messages.
        self.client.get('/logout')
        for path in ['/login', '/register']:
            html = self.client.get(path).get_data(as_text=True)
            self.assertEqual(vietnamese_left(html), [], path)
        failed = self.client.post('/login', data={'username': 'namtest', 'password': 'wrong-pass'})
        self.assertIn('Wrong username or password!', failed.get_data(as_text=True))

        self.switch('vi')
        html = self.client.get('/login').get_data(as_text=True)
        self.assertIn('<html lang="vi">', html)
        self.assertIn('Đăng nhập', html)

    def test_vietnamese_is_the_default(self):
        html = self.client.get('/').get_data(as_text=True)
        self.assertIn('<html lang="vi">', html)
        self.assertIn('Đề xuất cho bạn', html)
        self.assertRegex(html, r'class="on"[^>]*>VN</a>')
        self.assertNotRegex(html, r'class="on"[^>]*>EN</a>')

    def test_switch_links_return_to_the_current_page(self):
        from urllib.parse import parse_qs, urlparse

        self.switch('en')
        html = self.client.get('/search?q=matrix').get_data(as_text=True)
        self.assertRegex(html, r'class="on"[^>]*>EN</a>')
        links = re.findall(r'href="(/lang/(?:vi|en)\?[^"]+)"', html)
        self.assertEqual(len(links), 2)
        for link in links:
            self.assertEqual(
                parse_qs(urlparse(link.replace('&amp;', '&')).query)['next'], ['/search?q=matrix']
            )
        response = self.client.get(links[0].replace('&amp;', '&'))
        self.assertEqual(response.headers['Location'], '/search?q=matrix')
        self.assertIn('<html lang="vi">', self.client.get('/search?q=matrix').get_data(as_text=True))


class LanguageTests(unittest.TestCase):
    TEMPLATES = ROOT / 'app' / 'templates'

    def setUp(self):
        self.app = create_app(dict(TEST_CONFIG))
        self.client = self.app.test_client()

    def test_every_interface_string_has_an_english_translation(self):
        from app import i18n
        from app import services as svc

        keys = set()
        for template in self.TEMPLATES.glob('*.html'):
            keys.update(re.findall(r"_\('((?:[^'\\]|\\.)*)'", template.read_text(encoding='utf-8')))
        routes = (ROOT / 'app' / 'routes.py').read_text(encoding='utf-8')
        keys.update(re.findall(r"flash\('([^']*)'", routes))
        keys.update(i18n.JS_STRINGS.values())
        with self.app.app_context():
            keys.update(
                label
                for label, _ in svc.group_by_day(
                    [
                        {'last_ts': ts}
                        for ts in (
                            time.time(),
                            time.time() - 86400,
                            time.time() - 4 * 86400,
                            time.time() - 30 * 86400,
                        )
                    ]
                )
            )
        self.assertGreater(len(keys), 150)
        missing = sorted(k for k in keys if k not in i18n.EN)
        self.assertEqual(missing, [])
        untranslated = sorted(
            k
            for k, v in i18n.EN.items()
            if any(VIETNAMESE.search(x) for x in (v if isinstance(v, tuple) else (v,)))
        )
        self.assertEqual(untranslated, [])

    def test_javascript_has_no_hardcoded_vietnamese(self):
        script = (ROOT / 'app' / 'static' / 'js' / 'main.js').read_text(encoding='utf-8')
        self.assertEqual(vietnamese_left(script), [])

    def test_switch_validates_language_and_redirect_target(self):
        self.assertEqual(self.client.get('/lang/fr').status_code, 404)
        for bad in ['//evil.example/x', 'https://evil.example/', '/\\evil.example']:
            response = self.client.get('/lang/en', query_string={'next': bad})
            self.assertEqual(response.headers['Location'], '/', bad)
        response = self.client.get('/lang/en', query_string={'next': '/search?q=matrix'})
        self.assertEqual(response.headers['Location'], '/search?q=matrix')
        self.assertIn('lang=en', response.headers['Set-Cookie'])

    def test_english_formatting(self):
        from datetime import datetime as dt

        from app import i18n

        with self.app.test_request_context(headers={'Cookie': 'lang=en'}):
            self.assertEqual(i18n.runtime(136), '2 hr 16 min')
            self.assertEqual(i18n.duration(470), '7 min 50 sec')
            self.assertEqual(i18n.number(12002), '12,002')
            self.assertEqual(i18n.date(date(1999, 3, 30)), 'Mar 30, 1999')
            self.assertEqual(i18n.ago(time.time() - 3605), '1 hour ago')
            self.assertEqual(i18n.ago(time.time() - 3 * 86400 - 5), '3 days ago')
            self.assertEqual(i18n.genre_label('Science Fiction'), 'Science Fiction')
            self.assertEqual(str(i18n.gettext('{n} lần xem', n=1)), '1 view')
            self.assertEqual(str(i18n.gettext('Poster phim {title}', title='<b>')), 'Poster of &lt;b&gt;')
        with self.app.test_request_context():
            self.assertEqual(i18n.runtime(136), '2 giờ 16 phút')
            self.assertEqual(i18n.number(12002), '12.002')
            self.assertEqual(i18n.genre_label('Science Fiction'), 'Khoa học viễn tưởng')
            self.assertEqual(str(i18n.gettext('{n} lần xem', n=1)), '1 lần xem')
            self.assertEqual(i18n.timestamp(dt(2026, 12, 11, 21, 5).timestamp()), '21:05 · 11/12/2026')


if __name__ == '__main__':
    unittest.main()
