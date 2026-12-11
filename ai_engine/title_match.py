"""Match website movies to MovieLens training movies by normalized title + year.

Kept free of TensorFlow so data scripts can use it without loading the model.
Website movie IDs (TMDB) and training IDs (MovieLens) are different identity
systems: equal numbers never mean the same film.
"""

import re
import unicodedata

_YEAR_SUFFIX = re.compile(r'\((\d{4})\)\s*$')


def normalize_title(title):
    title = re.sub(r'\s*\(\d{4}\)\s*$', '', title).strip()
    # MovieLens stores e.g. "Godfather, The (1972)".
    title = re.sub(r'^(.*),\s*(The|A|An)$', r'\2 \1', title, flags=re.IGNORECASE)
    title = unicodedata.normalize('NFKD', title.casefold())
    return ''.join(char for char in title if char.isalnum())


_ALT_TITLE = re.compile(r'^(.*?)\s*\(([^()]+)\)\s*$')


def build_title_index(movie_map):
    """normalized title -> [(encoded training id, year)] from model_artifacts movie_map.

    MovieLens titles may carry an alternative name in parentheses, e.g.
    "Seven (Se7en) (1995)" or "Shichinin no samurai (Seven Samurai) (1954)";
    both names are indexed. The release year must still match when matching.
    """
    index = {}
    for encoded, info in movie_map.items():
        title = info['title']
        match = _YEAR_SUFFIX.search(title)
        year = int(match.group(1)) if match else None
        base = _YEAR_SUFFIX.sub('', title).strip()
        keys = {normalize_title(base)}
        alt = _ALT_TITLE.match(base)
        if alt and not alt.group(2).lower().startswith('a.k.a'):
            keys.update({normalize_title(alt.group(1)), normalize_title(alt.group(2))})
        # "Star Wars: Episode IV - A New Hope" is "Star Wars" (1977) on TMDB,
        # "...Episode V - The Empire Strikes Back" is "The Empire Strikes Back".
        if ': ' in base:
            prefix, rest = base.split(': ', 1)
            keys.add(normalize_title(prefix))
            if ' - ' in rest:
                keys.add(normalize_title(rest.split(' - ', 1)[1]))
        for key in keys:
            if key:
                index.setdefault(key, []).append((int(encoded), year))
    return index


def match_title(index, title, year):
    """Return the encoded training id, or None when missing or ambiguous."""
    candidates = index.get(normalize_title(title), [])
    if year:
        candidates = [item for item in candidates if item[1] == year]
    return candidates[0][0] if len(candidates) == 1 else None
