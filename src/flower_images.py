"""Collect one freely licensed photo per flower and color from Wikimedia Commons.

    python -m src.flower_images search     # find candidates, write web/images/candidates.json
    python -m src.flower_images research   # search again with data/raw/manual/image_queries.csv
    python -m src.flower_images download   # download the chosen candidate per flower, write credits.csv

Choices live in data/raw/manual/image_choices.csv (flower, color, candidate index or 'swatch').
Every image is reviewed by hand for species, color and watermarks before it is used.
"""

import html
import json
import re
import sys
import time
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
IMAGES_DIR = ROOT / "web" / "images"
CANDIDATES_PATH = IMAGES_DIR / "candidates.json"
CHOICES_PATH = ROOT / "data" / "raw" / "manual" / "image_choices.csv"
CREDITS_PATH = IMAGES_DIR / "credits.csv"
API = "https://commons.wikimedia.org/w/api.php"
HEADERS = {"User-Agent": "FlorifyImageCollector/1.0 (educational project)"}
FREE_LICENSES = re.compile(r"^(CC0|Public domain|PD|CC BY(-SA)? [1-4]\.0)", re.I)
# Search words for colors whose plain name finds poor photos.
COLOR_WORDS = {"Variegated": "striped", "Dark Red": "dark red", "Red and White": "red white",
               "Mixed": "mixed colors", "Bronze": "bronze orange"}


def slug(name, color):
    return re.sub(r"[^a-z0-9]+", "-", f"{name} {'' if color == 'Any' else color}".lower()).strip("-")


def query_for(name, color):
    words = "" if color == "Any" else COLOR_WORDS.get(color, color).lower() + " "
    return f"{words}{name.lower()} flower filetype:bitmap"


def strip_tags(text):
    return html.unescape(re.sub(r"<[^>]+>", "", text or "")).strip()


def get_json(params, attempts=6):
    """Commons rate-limits bursts; wait longer after each refused request."""
    for attempt in range(attempts):
        response = requests.get(API, params=params, headers=HEADERS, timeout=60)
        if response.ok and response.headers.get("content-type", "").startswith("application/json"):
            return response.json()
        time.sleep(5 * 2 ** attempt)
    response.raise_for_status()
    return {}


def search(name, color, limit=12, query=None):
    query = query or query_for(name, color)
    params = {"action": "query", "format": "json", "generator": "search", "gsrnamespace": 6,
              "gsrlimit": limit, "gsrsearch": query, "prop": "imageinfo",
              "iiprop": "url|extmetadata|size|mime", "iiurlwidth": 800}
    pages = get_json(params).get("query", {}).get("pages", {})
    candidates = []
    for page in sorted(pages.values(), key=lambda p: p.get("index", 0)):
        info = page["imageinfo"][0]
        meta = info.get("extmetadata", {})
        license_name = meta.get("LicenseShortName", {}).get("value", "")
        if info.get("mime") != "image/jpeg" or info.get("width", 0) < 800 or not FREE_LICENSES.match(license_name):
            continue
        candidates.append({
            "title": page["title"],
            "file_page": info["descriptionurl"],
            "thumb_url": info["thumburl"],
            "license": license_name,
            "license_url": meta.get("LicenseUrl", {}).get("value", ""),
            "author": strip_tags(meta.get("Artist", {}).get("value", ""))[:200],
        })
        if len(candidates) == 4:
            break
    return candidates


def run_search():
    flowers = pd.read_csv(ROOT / "models" / "flowers.csv")
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    found = json.loads(CANDIDATES_PATH.read_text()) if CANDIDATES_PATH.exists() else {}
    for row in flowers.itertuples():
        key = slug(row.name, row.color)
        if key in found:
            continue
        found[key] = {"name": row.name, "color": row.color, "query": query_for(row.name, row.color),
                      "candidates": search(row.name, row.color)}
        print(f"{key}: {len(found[key]['candidates'])} candidates", flush=True)
        CANDIDATES_PATH.write_text(json.dumps(found, indent=1))
        time.sleep(2)
    return found


QUERIES_PATH = ROOT / "data" / "raw" / "manual" / "image_queries.csv"


def run_research(queries_path=QUERIES_PATH):
    """Search again with hand-written queries (usually scientific names) for poorly matched flowers."""
    found = json.loads(CANDIDATES_PATH.read_text())
    for row in pd.read_csv(queries_path).itertuples():
        entry = found[row.slug]
        query = f"{row.query} filetype:bitmap"
        entry["query"], entry["candidates"] = query, search(entry["name"], entry["color"], query=query)
        print(f"{row.slug}: {len(entry['candidates'])} candidates", flush=True)
        CANDIDATES_PATH.write_text(json.dumps(found, indent=1))
        time.sleep(2)


def run_download():
    from PIL import Image

    found = json.loads(CANDIDATES_PATH.read_text())
    choices = pd.read_csv(CHOICES_PATH, dtype=str).set_index("slug")["choice"].to_dict()
    credits = []
    for key, entry in found.items():
        choice = choices.get(key, "0")
        if choice == "swatch" or not entry["candidates"]:
            continue
        candidate = entry["candidates"][int(choice)]
        path = IMAGES_DIR / f"{key}.jpg"
        if not path.exists():
            data = requests.get(candidate["thumb_url"], headers=HEADERS, timeout=60).content
            image = Image.open(BytesIO(data)).convert("RGB")
            image.thumbnail((800, 800))
            image.save(path, "JPEG", quality=82, optimize=True)
            time.sleep(0.3)
        credits.append({"slug": key, "name": entry["name"], "color": entry["color"], "file": path.name,
                        "title": candidate["title"], "author": candidate["author"], "license": candidate["license"],
                        "license_url": candidate["license_url"], "source": candidate["file_page"]})
    pd.DataFrame(credits).to_csv(CREDITS_PATH, index=False)
    print(f"{len(credits)} images, credits in {CREDITS_PATH}")


if __name__ == "__main__":
    command = {"search": run_search, "research": run_research, "download": run_download}[sys.argv[1]]
    command(*sys.argv[2:])
