"""Download every public source used by Florify and parse the flower books into flat records.

Run from the project root:
    python -m src.data_collection

Outputs:
    data/raw/goemotions/{train,validation,test}.csv
    data/raw/greenaway_31591.txt, data/raw/dumont_71779.txt   (public domain books)
    data/raw/web/*.html                                         (modern pages, not committed)
    data/raw/bouquet_captions.csv
    data/raw/flower_meanings_raw.csv                            (one row per source entry)
"""

import re
import time
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
USER_AGENT = "florify-research/1.0 (university ML project)"

# Gutenberg's main site rate-limits scripts, so we use the official PGLAF mirror.
BOOK_SOURCES = {
    "greenaway_31591.txt": "https://gutenberg.pglaf.org/3/1/5/9/31591/31591-8.txt",
    "dumont_71779.txt": "https://gutenberg.pglaf.org/7/1/7/7/71779/71779-0.txt",
}
BOOK_PAGES = {
    "greenaway": "https://www.gutenberg.org/ebooks/31591",
    "dumont": "https://www.gutenberg.org/ebooks/71779",
}
WEB_SOURCES = {
    "iastate": "https://yardandgarden.extension.iastate.edu/how-to/flowers-and-their-meanings-language-flowers",
    "almanac": "https://www.almanac.com/flower-meanings-language-flowers",
    "clemson": "https://hgic.clemson.edu/the-secret-language-of-flowers-for-valentines-day/",
    "saf": "https://safnow.org/aboutflowers/meanings-of-flowers/",
    "illinois": "https://extension.illinois.edu/blogs/ilriverhort/2014-01-10-meaning-flowers",
}

GOEMOTIONS_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion",
    "curiosity", "desire", "disappointment", "disapproval", "disgust", "embarrassment",
    "excitement", "fear", "gratitude", "grief", "joy", "love", "nervousness", "optimism",
    "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral",
]


def download_file(url, path, encoding=None):
    """Download a URL once. Later runs reuse the local copy."""
    if path.exists():
        return path.read_text(encoding=encoding or "utf-8")
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
    response.raise_for_status()
    if encoding:
        response.encoding = encoding
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(response.text, encoding=encoding or "utf-8")
    time.sleep(1)
    return response.text


def download_goemotions():
    """Save the simplified GoEmotions splits as CSV with labels joined by commas."""
    from datasets import load_dataset

    out_dir = RAW_DIR / "goemotions"
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("google-research-datasets/go_emotions", "simplified")
    for split in ["train", "validation", "test"]:
        path = out_dir / f"{split}.csv"
        if path.exists():
            continue
        frame = dataset[split].to_pandas()
        frame["labels"] = frame["labels"].apply(lambda ids: ",".join(str(i) for i in ids))
        frame[["id", "text", "labels"]].to_csv(path, index=False)
    return out_dir


def download_bouquet_captions():
    """Keep only the text captions of the bouquet image dataset (no images)."""
    from datasets import load_dataset

    path = RAW_DIR / "bouquet_captions.csv"
    if path.exists():
        return pd.read_csv(path)
    # The published split sizes do not match the files, so verification is disabled.
    dataset = load_dataset(
        "username13579/flower-bouquet-caption-dataset-sample", verification_mode="no_checks"
    )["train"]
    frame = pd.DataFrame({"caption": dataset["additional_feature"]})
    frame.to_csv(path, index=False)
    return frame


def parse_bouquet_caption(caption):
    """'A flower bouquet consisting of 5 peonies, 7 lisianthuses' -> {'peonies': 5, 'lisianthuses': 7}."""
    body = caption.split("consisting of", 1)[-1]
    return {name.strip(): int(count) for count, name in re.findall(r"(\d+)\s+([a-zA-Z' -]+)", body)}


def clean_meaning(text):
    text = re.sub(r"\s+", " ", text.replace("_", "")).strip()
    return text.strip(" .;,-")


def parse_greenaway(text):
    """Parse the alphabetical 'Name    _Meaning._' dictionary of Greenaway (1884)."""
    lines = text.replace("\r", "").split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith("Abecedary"))
    end = next(i for i, line in enumerate(lines) if line.startswith("Zinnia")) + 1
    # Entries are separated by blank lines and may wrap over two lines.
    blocks, current = [], []
    for line in lines[start:end]:
        if line.strip():
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)

    records = []
    for block in blocks:
        joined = " ".join(part.strip() for part in block)
        match = re.match(r"^(.*?)\s*_(.+)_\s*\.?$", joined)
        if not match:
            continue
        records.append({"raw_name": match.group(1).strip(" ,"), "meaning": clean_meaning(match.group(2))})
    return records


def parse_dumont(text):
    """Parse the 'Dictionary of Flowers' at the end of Dumont (1852).

    A name written as '----' repeats the previous name, '---- Rose' means '<previous> Rose'.
    """
    lines = text.replace("\r", "").split("\n")
    start = max(i for i, line in enumerate(lines) if line.startswith("Dictionary of Flowers")) + 3
    end = next(i for i in range(start, len(lines)) if lines[i].startswith("Yew")) + 1
    records, previous_name = [], ""
    for line in lines[start:end]:
        if not line.strip():
            continue
        # Name and meaning are separated by a run of at least two spaces.
        parts = re.split(r"\s{2,}", line.strip(), maxsplit=1)
        if len(parts) != 2:
            continue
        name, meaning = parts
        if name.startswith("----"):
            suffix = name.strip("-, ").strip()
            base = previous_name.split(",")[0]
            name = f"{base}, {suffix}" if suffix else previous_name
        else:
            previous_name = name
        records.append({"raw_name": name.strip(" ,"), "meaning": clean_meaning(meaning)})
    return records


def page_lines(html):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    return [line for line in soup.get_text("\n", strip=True).split("\n") if line.strip()]


IASTATE_VARIANTS = {
    "pink", "red", "purple", "white", "yellow", "blue", "orange", "lavender", "magenta", "mixed",
    "scarlet", "moss", "variegated", "striped", "solid color", "dark crimson",
    "white and red mixed", "white, dried", "white, withered", "tea", "damask", "thornless", "leaf",
}


def parse_iastate(html):
    """Iowa State lists flower and meaning lines, then color and meaning sub-lines, split by a long dash."""
    lines = page_lines(html)
    start = lines.index("Meaning of Flowers") + 1
    end = lines.index("Other Symbolism")
    text = "\n".join(lines[start:end])
    text = re.sub(r"\(see also:.*?\)", "", text, flags=re.S)
    # A line that starts with the dash continues the previous line.
    text = re.sub("\n\u2014", "\u2014", text)

    records, parent = [], ""
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if "\u2014" not in line:
            parent = line
            continue
        name, meaning = line.split("\u2014", 1)
        name = name.strip()
        if name.lower() in IASTATE_VARIANTS or re.match(r"^(bouquet|a single)", name.lower()):
            raw_name = f"{parent}, {name}" if name else parent
        elif name:
            parent = name
            raw_name = name
        else:
            raw_name = parent
        records.append({"raw_name": raw_name, "meaning": clean_meaning(meaning)})
    return records


def parse_almanac(html):
    """The Almanac page has a two-column table plus a short 'rose color' list."""
    soup = BeautifulSoup(html, "html.parser")
    records, parent = [], ""
    for row in soup.find("table").find_all("tr")[1:]:
        cells = [cell.get_text(" ", strip=True) for cell in row.find_all(["td", "th"])]
        if len(cells) != 2:
            continue
        name, meaning = cells
        name = re.sub(r"\s+,", ",", name).strip()
        if name.startswith(("–", "-")):
            name = f"{parent}, {name.strip('–- ')}"
        else:
            parent = name.split(",")[0].split("(")[0].strip()
        records.append({"raw_name": name, "meaning": clean_meaning(meaning)})

    lines = page_lines(html)
    start = next(i for i, line in enumerate(lines) if line.startswith("plays a huge role"))
    for i in range(start, start + 40):
        if lines[i].endswith(" rose") and lines[i + 1].startswith(":"):
            records.append({"raw_name": lines[i], "meaning": clean_meaning(lines[i + 1][1:])})
    return records


CLEMSON_FLOWERS = ["Roses", "Camellias", "Carnations", "Daffodils", "Daisies", "Hyacinths",
                   "Lily of the Valley", "Orchids", "Peonies", "Tulips", "Violets"]


def parse_clemson(html):
    """Clemson lists 'What X Symbolize' bullets and 'X Color Meanings' pairs."""
    lines = page_lines(html)
    records, flower, mode = [], None, None
    for i, line in enumerate(lines):
        if line.startswith("What ") and ("Symbolize" in line or "Mean" not in line):
            name = next((f for f in CLEMSON_FLOWERS if f in line), None)
            if name and "Symboliz" in line:
                flower, mode = name, "base"
                continue
        if line.endswith("Color Meanings"):
            mode = "color"
            continue
        if flower is None:
            continue
        if mode == "base":
            # The bullet list ends where the photo caption starts, e.g. 'Camellias ('.
            if "(" in line or len(line) > 30:
                mode = None
                continue
            records.append({"raw_name": flower, "meaning": clean_meaning(line)})
        elif mode == "color":
            if line.startswith("for ") and i > 0:
                records.append({"raw_name": f"{flower}, {lines[i - 1]}", "meaning": clean_meaning(line[4:])})
            elif not re.match(r"^(Red|Pink|White|Yellow|Blue|Purple|Orange)$", line):
                mode = None
    return records


def parse_saf(html):
    """The Society of American Florists table: 'Carnation, pink' | 'gratitude'."""
    soup = BeautifulSoup(html, "html.parser")
    records = []
    for row in soup.find("table").find_all("tr")[1:]:
        cells = [re.sub(r"\s+,", ",", cell.get_text(" ", strip=True)) for cell in row.find_all(["th", "td"])]
        if len(cells) == 2 and cells[1]:
            records.append({"raw_name": cells[0], "meaning": clean_meaning(cells[1].replace("/", ", "))})
    return records


MONTHS = {"January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"}
ILLINOIS_COLORS = {"pink", "red", "purple", "white", "yellow", "blue", "peach", "burgundy", "orange",
                   "red and white", "striped", "solid", "general"}


def parse_illinois(html):
    """Illinois Extension lists 'Month - Flower' headings, each followed by meanings or 'Color - meaning'."""
    lines = page_lines(html)
    start = lines.index("January - Carnation")
    end = lines.index("Special Occasion Flowers")
    records, flower, skipping = [], None, False
    for line in lines[start:end]:
        heading = re.match(r"^[A-Z][a-z]+ ?[-–] ?(.+)$", line)
        if heading and heading.group(0).split()[0] in MONTHS:
            name = heading.group(1)
            inner = re.search(r"\((.+)\)", name)
            flower, skipping = (inner.group(1) if inner else name).strip(), False
            continue
        # The 'Arranging the Rose' block describes stem counts, not colors.
        if line.startswith(("Arranging", "Colors of")):
            skipping = line.startswith("Arranging")
            continue
        if skipping or flower is None or line in {"Cottage garden flower", "In many garden paintings"}:
            continue
        parts = re.split(r"\s*[-–]\s+|\s*[-–]\s*(?=[A-Z\"])", line, maxsplit=1)
        if len(parts) == 2 and parts[0].lower() in ILLINOIS_COLORS:
            variant = "" if parts[0].lower() == "general" else parts[0]
            name = f"{flower}, {variant}" if variant else flower
            records.append({"raw_name": name, "meaning": clean_meaning(re.sub(r"\(.*?\)", "", parts[1]))})
        elif not line.startswith("Send armful"):
            records.append({"raw_name": flower, "meaning": clean_meaning(line.replace("Symbol of ", ""))})
    return records


# 19th century floral dictionaries on the Internet Archive (public domain, plain-text OCR).
ARCHIVE_BOOKS = {
    "hooper_1845": "ladysbookflower00hoop",
    "ward_lock_1877": "languageflowers00f",
    "turner_1884": "cu31924000576425",
}
EXTRA_WEB_SOURCES = {
    "missouri": "https://ipm.missouri.edu/meg/2023/2/floriography-DT",
    "rhs": "https://www.rhs.org.uk/education-learning/school-gardening/resources/curriculum-linked/the-meaning-of-flowers",
    "bfa": "https://britishfloristassociation.org/buying-flowers/the-language-of-flowers/",
}
EXTRA_RELIABILITY = {"missouri": "university_extension", "rhs": "horticultural_society",
                     "bfa": "florist_trade_association_uncited"}


def archive_text_url(item_id):
    return f"https://archive.org/download/{item_id}/{item_id}_djvu.txt"


def lines_between(text, start_pattern, end_pattern, start_at=0):
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.replace("\r", "").split("\n")]
    start = next(i for i in range(start_at, len(lines)) if re.match(start_pattern, lines[i]))
    end = next(i for i in range(start, len(lines)) if re.match(end_pattern, lines[i]))
    return lines[start:end + 1]


def parse_hooper(text):
    """Hooper (1845) dictionary lines look like 'Dahlia. \u2014 Instability.'"""
    records = []
    for line in lines_between(text, r"^Acacia\. ", r"^Zinnia\. "):
        match = re.match(r"^([A-Z][^.\u2014]{1,40})\. ?[\u2014-]+ ?-?(.+?)\.?$", line)
        if match:
            records.append({"raw_name": match.group(1).strip(" ,"), "meaning": clean_meaning(match.group(2))})
    return records


def parse_ward_lock(text):
    """Ward, Lock and Tyler (1877): 'Carnation, Striped. Refusal.' with poems between entries."""
    records = []
    for line in lines_between(text, r"^Acacia \. ", r"^Zinnia \. "):
        # Names are short; poem lines are long and never use the 'Name . Meaning' split.
        match = re.match(r"^([A-Z][A-Za-z' ,()-]{1,40}?) ?(?:\.{2,}|\. ) ?([A-Z][^.]{1,80})[.-]?$", line)
        if match:
            records.append({"raw_name": match.group(1).strip(" ,"), "meaning": clean_meaning(match.group(2))})
    return records


def parse_turner(text):
    """Turner (1884) contents list: 'Gladiolus \u2014 Ready armed, 144'."""
    records = []
    lines = [re.sub(r"\s+", " ", line).strip() for line in text.split("\n")[:1300]]
    for line in lines:
        match = re.match(r"^([A-Z][A-Za-z' ()-]{1,40}?) \u2014 ([A-Za-z][^\u2014]{1,80}?)[,.]? ?\d*$", line)
        if match:
            # OCR leaves page numbers such as ', 18S' at the end of some meanings.
            meaning = re.sub(r",\s*\S*[\d'\"]\S*$", "", match.group(2))
            records.append({"raw_name": match.group(1), "meaning": clean_meaning(meaning)})
    return records


def parse_missouri(html):
    """University of Missouri table: rows of [Flower, Meaning] pairs, three pairs per row."""
    soup = BeautifulSoup(html, "html.parser")
    records = []
    for row in soup.find("table").find_all("tr"):
        cells = [cell.get_text(" ", strip=True) for cell in row.find_all(["td", "th"])]
        for name, meaning in zip(cells[0::2], cells[1::2]):
            if name and meaning and name.lower() != "flower":
                records.append({"raw_name": name, "meaning": clean_meaning(meaning)})
    return records


def parse_rhs(html):
    """RHS list items: 'Carnation : red - alas for my poor heart, striped - refusal'."""
    soup = BeautifulSoup(html, "html.parser")
    heading = next(h for h in soup.find_all(["h2", "h3"]) if "meanings" in h.get_text().lower())
    records = []
    for item in heading.find_next("ul").find_all("li", recursive=False):
        name, rest = (re.split(r"\s*:\s", item.get_text(" ", strip=True), maxsplit=1) + [""])[:2]
        name = re.sub(r"\(.*?\)", "", name).strip()
        if len(name) > 40:
            continue  # one item on the page carries glossary text instead of a flower name
        for part in re.split(r"[;,] (?=[a-z]+ - )", rest):
            color, dash, meaning = part.partition(" - ")
            raw_name = f"{name}, {color}" if dash else name
            records.append({"raw_name": raw_name, "meaning": clean_meaning((meaning if dash else part).strip("\u2018\u2019 "))})
    return records


def parse_bfa(html):
    """British Florist Association: alternating 'Name' and 'Meaning' lines."""
    lines = page_lines(html)
    start = next(i for i, line in enumerate(lines) if "Here are just a few" in line)
    end = next(i for i, line in enumerate(lines) if line.startswith("Depending on which month"))
    block = []
    for line in lines[start + 1:end]:
        if line.startswith("Each colour"):
            continue
        # The rose entry is a sentence: '... Roses symbolize Love and Good fortune. ...'
        symbolized = re.search(r"symboli[sz]e (.+?)\.", line)
        block.append(symbolized.group(1).replace(" and ", ", ") if symbolized else line)
    records = []
    for name, meaning in zip(block[0::2], block[1::2]):
        records.append({"raw_name": re.sub(r"\(.*?\)", "", name).strip(), "meaning": clean_meaning(meaning.replace("/", ","))})
    return records


def collect_flower_meanings():
    """Download all flower sources and return one flat table of raw (name, meaning) records."""
    rows = []
    books = {name: download_file(url, RAW_DIR / name, encoding="latin-1" if "greenaway" in name else "utf-8")
             for name, url in BOOK_SOURCES.items()}
    for record in parse_greenaway(books["greenaway_31591.txt"]):
        rows.append({**record, "source": "greenaway_1884", "source_url": BOOK_PAGES["greenaway"],
                     "source_type": "public_domain_book", "era": "Victorian", "reliability": "historical_primary"})
    for record in parse_dumont(books["dumont_71779.txt"]):
        rows.append({**record, "source": "dumont_1852", "source_url": BOOK_PAGES["dumont"],
                     "source_type": "public_domain_book", "era": "Victorian", "reliability": "historical_primary"})

    parsers = {"iastate": parse_iastate, "almanac": parse_almanac, "clemson": parse_clemson,
               "saf": parse_saf, "illinois": parse_illinois}
    reliability = {"iastate": "university_extension", "almanac": "editorial_reference",
                   "clemson": "university_extension", "saf": "florist_trade_association",
                   "illinois": "university_extension"}
    for name, url in WEB_SOURCES.items():
        html = download_file(url, RAW_DIR / "web" / f"{name}.html")
        for record in parsers[name](html):
            rows.append({**record, "source": name, "source_url": url, "source_type": "web_page",
                         "era": "Modern", "reliability": reliability[name]})

    # Sources added later are appended, so earlier record ids stay stable.
    book_parsers = {"hooper_1845": parse_hooper, "ward_lock_1877": parse_ward_lock, "turner_1884": parse_turner}
    for name, item_id in ARCHIVE_BOOKS.items():
        text = download_file(archive_text_url(item_id), RAW_DIR / "archive" / f"{item_id}.txt")
        for record in book_parsers[name](text):
            rows.append({**record, "source": name, "source_url": f"https://archive.org/details/{item_id}",
                         "source_type": "public_domain_book", "era": "Victorian", "reliability": "historical_primary"})
    web_parsers = {"missouri": parse_missouri, "rhs": parse_rhs, "bfa": parse_bfa}
    for name, url in EXTRA_WEB_SOURCES.items():
        html = download_file(url, RAW_DIR / "web" / f"{name}.html")
        for record in web_parsers[name](html):
            rows.append({**record, "source": name, "source_url": url, "source_type": "web_page",
                         "era": "Modern", "reliability": EXTRA_RELIABILITY[name]})

    frame = pd.DataFrame(rows)
    frame.insert(0, "record_id", range(1, len(frame) + 1))
    frame.to_csv(RAW_DIR / "flower_meanings_raw.csv", index=False)
    return frame


if __name__ == "__main__":
    meanings = collect_flower_meanings()
    print(meanings.groupby("source").size().to_string())
    print("GoEmotions saved to", download_goemotions())
    captions = download_bouquet_captions()
    print("Bouquet captions:", len(captions))
