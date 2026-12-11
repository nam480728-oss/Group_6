"""Shrink downloaded posters: PNG/WebP/large JPEG -> JPEG (max 330 px wide, quality 85).

Updates the `poster` column of data/catalog.csv when a file changes extension.
Called automatically at the end of scripts/build_catalog.py; can be run alone:
    python scripts/optimize_posters.py
Requires Pillow (only for this data script, the website does not need it).
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POSTER_DIR = ROOT / 'app' / 'static' / 'posters'
CATALOG_PATH = ROOT / 'data' / 'catalog.csv'
MAX_WIDTH = 330
MAX_JPEG_BYTES = 90_000


def optimize_file(path):
    """Return the new file name, or None when the file was left untouched."""
    from PIL import Image

    if path.suffix.lower() == '.svg':
        return None
    if path.suffix.lower() in ('.jpg', '.jpeg') and path.stat().st_size <= MAX_JPEG_BYTES:
        return None
    with Image.open(path) as image:
        image.load()
        if image.mode in ('RGBA', 'LA', 'P'):
            image = image.convert('RGBA')
            background = Image.new('RGB', image.size, (255, 255, 255))
            background.paste(image, mask=image.split()[-1])
            image = background
        else:
            image = image.convert('RGB')
        if image.width > MAX_WIDTH:
            image = image.resize((MAX_WIDTH, round(image.height * MAX_WIDTH / image.width)), Image.LANCZOS)
        target = path.with_suffix('.jpg')
        temp = path.with_name(path.stem + '.tmp.jpg')
        image.save(temp, 'JPEG', quality=85, optimize=True, progressive=True)
    if path != target and path.exists():
        path.unlink()
    temp.replace(target)
    return target.name


def optimize_all():
    renamed, before = {}, sum(p.stat().st_size for p in POSTER_DIR.iterdir())
    for path in sorted(POSTER_DIR.iterdir()):
        new_name = optimize_file(path)
        if new_name and new_name != path.name:
            renamed[f'posters/{path.name}'] = f'posters/{new_name}'
    after = sum(p.stat().st_size for p in POSTER_DIR.iterdir())
    if renamed and CATALOG_PATH.exists():
        with CATALOG_PATH.open(encoding='utf-8', newline='') as file:
            reader = csv.DictReader(file)
            fields, rows = reader.fieldnames, list(reader)
        for row in rows:
            row['poster'] = renamed.get(row['poster'], row['poster'])
        with CATALOG_PATH.open('w', encoding='utf-8', newline='') as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    print(f'Poster: {before / 1e6:.1f} MB -> {after / 1e6:.1f} MB, đổi định dạng {len(renamed)} file')
    return renamed


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    optimize_all()
