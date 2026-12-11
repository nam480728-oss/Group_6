"""Build data/catalog.csv and app/static/posters/ from the TMDB 5000 dataset.

Steps
1. Read the raw Kaggle "TMDB 5000 Movie Dataset" CSVs (movies + credits).
2. Pick ~600 films: ~500 the trained model knows (title/year match with
   MovieLens 1M), the rest highly rated films so every genre is covered.
3. Enrich with runtime, tagline, director, top cast, popularity...
4. Real posters: TMDB id -> Wikidata (P4947) -> English Wikipedia article ->
   infobox image (pageprops.page_image) -> thumbnail downloaded locally.
5. Trailers: Wikidata P1651 YouTube ids, verified with YouTube oEmbed. Paid
   "YouTube Movies" rentals are rejected because they cannot play embedded.

Network results are cached in data/.cache/, so re-running is cheap and the
website itself never needs these services.

Usage:
    python scripts/build_catalog.py [--raw-dir DIR] [--size 600] [--matched 500]
"""

import argparse
import csv
import html
import http.client
import json
import pickle
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ai_engine.title_match import build_title_index, match_title  # noqa: E402

# Put tmdb_5000_movies.csv and tmdb_5000_credits.csv (Kaggle) here, or pass --raw-dir.
DEFAULT_RAW_DIR = ROOT / 'data' / 'raw'
CATALOG_PATH = ROOT / 'data' / 'catalog.csv'
CACHE_DIR = ROOT / 'data' / '.cache'
POSTER_DIR = ROOT / 'app' / 'static' / 'posters'
ARTIFACTS_PATH = ROOT / 'ai_engine' / 'model_artifacts.pkl'
USER_AGENT = 'CS467-Group6-student-project/1.0 (educational demo; low request rate)'
THUMB_WIDTH = 330

# Films the demo account watches (scripts/seed_demo_user.py) must be present.
REQUIRED_IDS = {
    603,
    280,
    218,
    348,
    679,
    11,
    1891,
    105,
    165,
    329,
    78,
    562,
    85,
    89,
    607,
    602,
    98,  # sci-fi / action
    238,
    240,
    680,
    769,
    278,
    500,
    807,
    274,
    13,
    597,
    197,
    857,
    1366,  # crime / drama
    862,
    863,
    8587,
    812,
    2493,
    10530,
    694,  # family / animation / horror
}

CSV_FIELDS = [
    'movieId',
    'title',
    'genres',
    'overview',
    'release_date',
    'rating',
    'vote_count',
    'popularity',
    'runtime',
    'tagline',
    'original_language',
    'director',
    'cast',
    'poster',
    'trailer_youtube_id',
    'trailer_title',
    'wikipedia_url',
    'model_match',
]


class DataOnlyUnpickler(pickle.Unpickler):
    """model_artifacts.pkl holds only dicts/ints/strings: refuse any code object."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f'blocked global {module}.{name}')


def http_get(url, data=None, expect_json=True, tries=6):
    headers = {'User-Agent': USER_AGENT}
    if data is not None:
        headers['Content-Type'] = 'application/x-www-form-urlencoded'
    for attempt in range(tries):
        try:
            request = urllib.request.Request(url, data=data, headers=headers)
            with urllib.request.urlopen(request, timeout=90) as response:
                body = response.read()
            return json.loads(body) if expect_json else body
        except urllib.error.HTTPError as error:
            if error.code in (401, 403, 404) and not expect_json:
                raise
            if error.code in (401, 403, 404):
                return None
            if error.code not in (429, 500, 502, 503, 504) or attempt == tries - 1:
                raise
            wait = int(error.headers.get('Retry-After') or 0) or 10 * (attempt + 1)
            print(f'  HTTP {error.code}, waiting {min(wait, 90)}s')
            time.sleep(min(wait, 90))
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException) as error:
            if attempt == tries - 1:
                raise
            print(f'  network error {error}, retrying')
            time.sleep(5 * (attempt + 1))
    return None


def load_cache(name):
    path = CACHE_DIR / f'{name}.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}


def save_cache(name, data):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / f'{name}.json').write_text(json.dumps(data, ensure_ascii=False, indent=0), encoding='utf-8')


def names(json_text):
    try:
        return [item['name'] for item in json.loads(json_text or '[]')]
    except (ValueError, TypeError, KeyError):
        return []


def read_raw(raw_dir):
    csv.field_size_limit(10**9)
    with (raw_dir / 'tmdb_5000_movies.csv').open(encoding='utf-8', newline='') as file:
        movies = list(csv.DictReader(file))
    with (raw_dir / 'tmdb_5000_credits.csv').open(encoding='utf-8', newline='') as file:
        credits = {row['movie_id']: row for row in csv.DictReader(file)}
    rows = []
    for movie in movies:
        credit = credits.get(movie['id'], {})
        cast = sorted(json.loads(credit.get('cast') or '[]'), key=lambda person: person.get('order', 99))
        crew = json.loads(credit.get('crew') or '[]')
        directors = [person['name'] for person in crew if person.get('job') == 'Director']
        rows.append(
            {
                'movieId': int(movie['id']),
                'title': movie['title'].strip(),
                'genres': ', '.join(names(movie['genres'])),
                'overview': (movie['overview'] or '').strip(),
                'release_date': movie['release_date'].strip(),
                'rating': float(movie['vote_average'] or 0),
                'vote_count': int(float(movie['vote_count'] or 0)),
                'popularity': round(float(movie['popularity'] or 0), 3),
                'runtime': int(float(movie['runtime']))
                if movie['runtime'] and float(movie['runtime']) > 0
                else '',
                'tagline': (movie['tagline'] or '').strip(),
                'original_language': movie['original_language'],
                'director': ', '.join(dict.fromkeys(directors[:2])),
                'cast': ', '.join(person['name'] for person in cast[:5]),
            }
        )
    return rows


def select_movies(rows, size, matched_target):
    with ARTIFACTS_PATH.open('rb') as file:
        movie_map = DataOnlyUnpickler(file).load()['movie_map']
    index = build_title_index(movie_map)
    for row in rows:
        year = int(row['release_date'][:4]) if row['release_date'] else None
        row['model_match'] = match_title(index, row['title'], year) is not None
    usable = [row for row in rows if row['overview'] and row['genres'] and row['release_date']]

    def weighted(row, minimum=200):
        # IMDb-style weighted rating: avoids 10/10 films with a single vote.
        votes = row['vote_count']
        return votes / (votes + minimum) * row['rating'] + minimum / (votes + minimum) * 6.2

    chosen = {row['movieId']: row for row in usable if row['movieId'] in REQUIRED_IDS}
    for row in sorted((r for r in usable if r['model_match']), key=lambda r: -r['vote_count']):
        if sum(r['model_match'] for r in chosen.values()) >= matched_target:
            break
        chosen.setdefault(row['movieId'], row)

    others = sorted(
        (r for r in usable if not r['model_match'] and r['vote_count'] >= 30), key=lambda r: -weighted(r)
    )
    all_genres = sorted({g for r in usable for g in r['genres'].split(', ')})
    # Make sure every genre has a reasonable shelf (Documentary, Foreign, TV Movie are rare).
    for genre in all_genres:
        have = sum(genre in r['genres'].split(', ') for r in chosen.values())
        for row in (r for r in others if genre in r['genres'].split(', ') and r['movieId'] not in chosen):
            if have >= 12 or len(chosen) >= size:
                break
            chosen[row['movieId']] = row
            have += 1
    for row in others:
        if len(chosen) >= size:
            break
        chosen.setdefault(row['movieId'], row)
    return sorted(chosen.values(), key=lambda r: r['movieId'])


def wikidata_lookup(ids):
    cache = load_cache('wikidata')
    missing = [str(i) for i in ids if str(i) not in cache]
    for start in range(0, len(missing), 150):
        batch = missing[start : start + 150]
        print(f'Wikidata {start + len(batch)}/{len(missing)}')
        values = ' '.join(f'"{i}"' for i in batch)
        query = f"""SELECT ?tmdb ?article ?yt WHERE {{
          VALUES ?tmdb {{ {values} }} ?film wdt:P4947 ?tmdb .
          OPTIONAL {{ ?article schema:about ?film ; schema:isPartOf <https://en.wikipedia.org/> . }}
          OPTIONAL {{ ?film wdt:P1651 ?yt . }} }}"""
        result = http_get(
            'https://query.wikidata.org/sparql',
            urllib.parse.urlencode({'query': query, 'format': 'json'}).encode(),
        )
        for tmdb in batch:
            cache.setdefault(tmdb, {'article': None, 'youtube': []})
        for binding in result['results']['bindings']:
            entry = cache[binding['tmdb']['value']]
            if 'article' in binding and not entry['article']:
                entry['article'] = urllib.parse.unquote(
                    binding['article']['value'].rsplit('/', 1)[1]
                ).replace('_', ' ')
            if 'yt' in binding and binding['yt']['value'] not in entry['youtube']:
                entry['youtube'].append(binding['yt']['value'])
        save_cache('wikidata', cache)
        time.sleep(2)
    return cache


def wikipedia_posters(articles):
    """article title -> poster thumbnail URL (or None)."""
    cache = load_cache('wikipedia_posters')
    todo = [a for a in articles if a not in cache]
    for start in range(0, len(todo), 50):
        batch = todo[start : start + 50]
        print(f'Wikipedia {start + len(batch)}/{len(todo)}')
        result = http_get(
            'https://en.wikipedia.org/w/api.php?'
            + urllib.parse.urlencode(
                {
                    'action': 'query',
                    'format': 'json',
                    'redirects': 1,
                    'prop': 'pageprops',
                    'ppprop': 'page_image|page_image_free',
                    'titles': '|'.join(batch),
                }
            )
        )
        back = {}
        for step in result['query'].get('normalized', []) + result['query'].get('redirects', []):
            back[step['to']] = back.get(step['from'], step['from'])
        files = {}
        for page in result['query']['pages'].values():
            source = back.get(page.get('title'), page.get('title'))
            props = page.get('pageprops', {})
            files[source] = props.get('page_image') or props.get('page_image_free')
        wanted = sorted({f for f in files.values() if f})
        urls = {}
        if wanted:
            info = http_get(
                'https://en.wikipedia.org/w/api.php?'
                + urllib.parse.urlencode(
                    {
                        'action': 'query',
                        'format': 'json',
                        'prop': 'imageinfo',
                        'iiprop': 'url',
                        'iiurlwidth': THUMB_WIDTH,
                        'titles': '|'.join('File:' + f for f in wanted),
                    }
                )
            )
            norm = {n['to']: n['from'] for n in info['query'].get('normalized', [])}
            for page in info['query']['pages'].values():
                title = norm.get(page['title'], page['title'])
                details = (page.get('imageinfo') or [{}])[0]
                url = details.get('thumburl') or details.get('url')
                urls[title.removeprefix('File:').replace(' ', '_')] = url
                urls[title.removeprefix('File:')] = url
        for article in batch:
            file_name = files.get(article)
            cache[article] = (
                urls.get(file_name) or urls.get((file_name or '').replace('_', ' ')) if file_name else None
            )
        save_cache('wikipedia_posters', cache)
        time.sleep(3)
    return cache


def download_poster(movie_id, url):
    """Download once; return the static path relative to app/static."""
    suffix = Path(urllib.parse.urlparse(url).path).suffix.lower()
    suffix = suffix if suffix in ('.jpg', '.jpeg', '.png', '.webp', '.gif') else '.jpg'
    target = POSTER_DIR / f'{movie_id}{suffix}'
    if not target.exists():
        body = http_get(url, expect_json=False)
        target.write_bytes(body)
        time.sleep(0.8)
    return f'posters/{target.name}'


GENRE_COLORS = {
    'Action': '#dc2626',
    'Adventure': '#ea580c',
    'Animation': '#d97706',
    'Comedy': '#ca8a04',
    'Crime': '#334155',
    'Documentary': '#0f766e',
    'Drama': '#4f46e5',
    'Family': '#16a34a',
    'Fantasy': '#9333ea',
    'Foreign': '#0891b2',
    'History': '#92400e',
    'Horror': '#111827',
    'Music': '#db2777',
    'Mystery': '#4338ca',
    'Romance': '#e11d48',
    'Science Fiction': '#0284c7',
    'TV Movie': '#64748b',
    'Thriller': '#7f1d1d',
    'War': '#3f6212',
    'Western': '#b45309',
}


def fallback_poster(row):
    """Generated cover (title + genre colour) instead of a wrong image."""
    genre = row['genres'].split(', ')[0]
    color = GENRE_COLORS.get(genre, '#15803d')
    words, lines, line = row['title'].split(), [], ''
    for word in words:
        if len(line) + len(word) > 14 and line:
            lines.append(line)
            line = word
        else:
            line = f'{line} {word}'.strip()
    lines.append(line)
    text = ''.join(
        f'<tspan x="165" dy="{0 if i == 0 else 40}">{html.escape(part)}</tspan>'
        for i, part in enumerate(lines[:5])
    )
    year = row['release_date'][:4]
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="330" height="495" viewBox="0 0 330 495">
<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{color}"/><stop offset="1" stop-color="#052e16"/></linearGradient></defs>
<rect width="330" height="495" fill="url(#g)"/>
<circle cx="275" cy="70" r="120" fill="#ffffff" opacity="0.07"/>
<text x="165" y="{230 - 20 * (len(lines[:5]) - 1)}" fill="#fff" font-family="Segoe UI, Arial, sans-serif" font-size="32" font-weight="700" text-anchor="middle">{text}</text>
<text x="165" y="440" fill="#dcfce7" font-family="Segoe UI, Arial, sans-serif" font-size="18" text-anchor="middle">{html.escape(genre)} · {year}</text>
</svg>'''
    target = POSTER_DIR / f'{row["movieId"]}.svg'
    target.write_text(svg, encoding='utf-8')
    return f'posters/{target.name}'


def verify_trailers(candidates):
    """youtube id -> {'ok': bool, 'title': str} via oEmbed (no API key)."""
    cache = load_cache('youtube_oembed')
    todo = [video for video in candidates if video not in cache]
    for count, video in enumerate(todo, 1):
        if count % 25 == 0:
            print(f'YouTube oEmbed {count}/{len(todo)}')
        data = http_get(
            'https://www.youtube.com/oembed?'
            + urllib.parse.urlencode({'url': f'https://www.youtube.com/watch?v={video}', 'format': 'json'})
        )
        # "YouTube Movies" uploads are paid rentals: not playable when embedded.
        ok = bool(data) and data.get('author_name') != 'YouTube Movies'
        cache[video] = {
            'ok': ok,
            'title': (data or {}).get('title', ''),
            'author': (data or {}).get('author_name', ''),
        }
        if count % 25 == 0:
            save_cache('youtube_oembed', cache)
        time.sleep(0.3)
    save_cache('youtube_oembed', cache)
    return cache


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        '--raw-dir',
        type=Path,
        default=DEFAULT_RAW_DIR,
        help='folder with tmdb_5000_movies.csv and tmdb_5000_credits.csv',
    )
    parser.add_argument('--size', type=int, default=600)
    parser.add_argument('--matched', type=int, default=500, help='how many films matched to the model')
    args = parser.parse_args()

    rows = select_movies(read_raw(args.raw_dir), args.size, args.matched)
    print(f'Chọn {len(rows)} phim, {sum(r["model_match"] for r in rows)} phim khớp model')

    wikidata = wikidata_lookup([r['movieId'] for r in rows])
    articles = sorted(
        {
            wikidata[str(r['movieId'])]['article']
            for r in rows
            if wikidata.get(str(r['movieId']), {}).get('article')
        }
    )
    posters = wikipedia_posters(articles)
    youtube = verify_trailers(
        sorted({v for r in rows for v in wikidata.get(str(r['movieId']), {}).get('youtube', [])})
    )

    POSTER_DIR.mkdir(parents=True, exist_ok=True)
    real_posters = trailers = 0
    for number, row in enumerate(rows, 1):
        entry = wikidata.get(str(row['movieId']), {})
        article = entry.get('article')
        row['wikipedia_url'] = (
            ('https://en.wikipedia.org/wiki/' + urllib.parse.quote(article.replace(' ', '_')))
            if article
            else ''
        )
        url = posters.get(article) if article else None
        row['poster'] = ''
        if url:
            try:
                row['poster'] = download_poster(row['movieId'], url)
                real_posters += 1
            except urllib.error.HTTPError as error:
                print(f'  poster {row["movieId"]} failed: {error}')
        if not row['poster']:
            row['poster'] = fallback_poster(row)
        if number % 50 == 0:
            print(f'Poster {number}/{len(rows)}')
        playable = [v for v in entry.get('youtube', []) if youtube.get(v, {}).get('ok')]
        # Prefer an actual trailer/teaser over clips when several exist.
        playable.sort(
            key=lambda v: 0 if any(w in youtube[v]['title'].lower() for w in ('trailer', 'teaser')) else 1
        )
        row['trailer_youtube_id'] = playable[0] if playable else ''
        row['trailer_title'] = youtube[playable[0]]['title'] if playable else ''
        trailers += bool(playable)

    CATALOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CATALOG_PATH.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in CSV_FIELDS})

    try:
        from scripts.optimize_posters import optimize_all

        optimize_all()
    except ImportError:
        print('Chưa cài Pillow: bỏ qua bước nén poster (pip install pillow).')

    genres = Counter(g for r in rows for g in r['genres'].split(', '))
    total = len(rows)
    print('\n=== BÁO CÁO ===')
    print(f'Tổng số phim: {total}')
    print(
        f'Khớp model: {sum(r["model_match"] for r in rows)} ({sum(r["model_match"] for r in rows) * 100 // total}%)'
    )
    print(
        f'Poster thật: {real_posters} ({real_posters * 100 // total}%), ảnh bìa tạo tự động: {total - real_posters}'
    )
    print(f'Có trailer YouTube xem được: {trailers} ({trailers * 100 // total}%)')
    print('Thể loại:', ', '.join(f'{g} {n}' for g, n in genres.most_common()))
    missing_required = REQUIRED_IDS - {r['movieId'] for r in rows}
    if missing_required:
        print('THIẾU phim bắt buộc:', sorted(missing_required))
    print(f'Đã ghi {CATALOG_PATH.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
