"""Clean GoEmotions and turn raw flower meaning records into a bouquet flower table.

Run from the project root:
    python -m src.preprocessing
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_collection import GOEMOTIONS_LABELS

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MANUAL_DIR = RAW_DIR / "manual"

NUM_LABELS = len(GOEMOTIONS_LABELS)


# GoEmotions

def normalize_text(text):
    """Light cleaning for transformer input: keep punctuation, case, negation and emoji."""
    if not isinstance(text, str):
        return ""
    text = text.replace("​", " ").replace("&amp;", "&")
    return re.sub(r"\s+", " ", text).strip()


def labels_to_multi_hot(label_string):
    """'15,18' -> 28-dim vector with ones at positions 15 and 18."""
    vector = np.zeros(NUM_LABELS, dtype=np.float32)
    for label_id in str(label_string).split(","):
        if label_id.strip():
            vector[int(label_id)] = 1.0
    return vector


def load_goemotions_split(split):
    """Return a cleaned split with a 'text' column and a (n, 28) multi-hot matrix Y."""
    frame = pd.read_csv(RAW_DIR / "goemotions" / f"{split}.csv", dtype={"labels": str})
    frame["text"] = frame["text"].apply(normalize_text)
    frame = frame[frame["text"].str.len() > 0].reset_index(drop=True)
    Y = np.stack(frame["labels"].apply(labels_to_multi_hot).to_numpy())
    return frame, Y


def leakage_report(splits):
    """Count duplicate texts inside each split and exact text overlap between splits."""
    report = {}
    for name, frame in splits.items():
        report[f"{name}_rows"] = len(frame)
        report[f"{name}_duplicate_texts"] = int(frame["text"].duplicated().sum())
    texts = {name: set(frame["text"]) for name, frame in splits.items()}
    report["train_validation_overlap"] = len(texts["train"] & texts["validation"])
    report["train_test_overlap"] = len(texts["train"] & texts["test"])
    report["validation_test_overlap"] = len(texts["validation"] & texts["test"])
    return report


# Flowers

COLOR_WORDS = [
    ("white and red together", "Red and White"), ("white and red mixed", "Red and White"),
    ("deep, dark crimson", "Dark Red"), ("dark crimson", "Dark Red"), ("deep red", "Dark Red"),
    ("party-coloured", "Variegated"), ("variegated", "Variegated"), ("striped", "Variegated"),
    ("scarlet", "Red"), ("red & white", "Red and White"), ("red and white", "Red and White"),
    ("red", "Red"), ("pink", "Pink"), ("white", "White"),
    ("yellow", "Yellow"), ("orange", "Orange"), ("purple", "Purple"), ("blue", "Blue"),
    ("lavender", "Lavender"), ("coral", "Coral"), ("magenta", "Magenta"), ("mixed", "Mixed"),
    ("peach", "Peach"), ("burgundy", "Burgundy"), ("bronze", "Bronze"),
    # Named lily cultivars with a fixed color: Casablanca is white, Stargazer is pink.
    ("casablanca", "White"), ("stargazer", "Pink"),
]
# Qualifiers that name a common form of the same flower, so the meaning still applies.
ALLOWED_QUALIFIERS = {"garden", "wild", "single", "double", "dwarf", "tall", "common", "spring",
                      "china", "flower", "blossom", "bouquet", "of", "mature", "bloom", "full"}


def singular(word):
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith(("is", "us", "ss", "'s")) and len(word) > 3:
        return word[:-1]
    return word


def name_words(text):
    text = text.lower().replace("’", "'").replace("(", ",").replace(")", ",")
    return [singular(word) for word in re.findall(r"[a-z'!-]+", text)]


def load_catalog():
    catalog = pd.read_csv(MANUAL_DIR / "bouquet_catalog.csv")
    catalog["alias_list"] = catalog["aliases"].str.split("|")
    return catalog


def extract_color(raw_name):
    """Return (color, name without the color words). Color is 'Any' when none is given."""
    text = re.sub(r"\s+", " ", raw_name.lower().replace("’", "'"))
    for phrase, color in COLOR_WORDS:
        if re.search(rf"\b{re.escape(phrase)}\b", text):
            return color, re.sub(rf"\b{re.escape(phrase)}\b", " ", text)
    return "Any", text


def match_flower(raw_name, catalog):
    """Map a raw source name such as 'Carnation, Red carnation' to ('Carnation', 'Red').

    Returns (None, color) when the name is a different species or a non-bouquet plant.
    """
    # Try the whole name first so 'Orange blossom' and 'Lavender' keep their color word.
    whole_name_match = find_alias(set(name_words(raw_name)), catalog)
    if whole_name_match:
        return whole_name_match, "Any"
    color, rest = extract_color(raw_name)
    return find_alias(set(name_words(rest)), catalog), color


def find_alias(words, catalog):
    """Return the catalog flower whose longest alias covers the words, or None."""
    best, best_length = None, 0
    for _, row in catalog.iterrows():
        for alias in row["alias_list"]:
            alias_words = set(name_words(alias))
            leftover = words - alias_words
            if alias_words <= words and leftover <= ALLOWED_QUALIFIERS and len(alias_words) > best_length:
                best, best_length = row["flower"], len(alias_words)
    return best


def split_phrases(meaning):
    """'Love, I love you' -> ['love', 'i love you']."""
    meaning = meaning.lower().replace("’", "'").replace("\u2014", ",")
    phrases = [re.sub(r"^(and|or|also) ", "", p.strip(" .;:'\"\u2018\u2019")) for p in re.split(r"[,;.]", meaning)]
    return [p for p in phrases if p]


def load_rules():
    rules = json.loads((MANUAL_DIR / "symbolism_rules.json").read_text())
    rules["compiled_emotions"] = [(re.compile(rf"\b(?:{pattern})\b"), weights)
                                  for pattern, weights in rules["emotion_rules"]]
    rules["compiled_occasions"] = {name: re.compile(rf"\b(?:{pattern})")
                                   for name, pattern in rules["occasion_rules"].items()}
    rules["compiled_negative"] = re.compile(rf"\b(?:{rules['negative_pattern']})")
    rules["compiled_grief"] = re.compile(rf"\b(?:{rules['grief_pattern']})")
    return rules


def occasions_for(text, rules):
    return sorted(name for name, pattern in rules["compiled_occasions"].items() if pattern.search(text))


def apply_corrections(raw):
    """Fix OCR and typo damage listed in ocr_corrections.csv. An empty correction drops the record."""
    fixes = pd.read_csv(MANUAL_DIR / "ocr_corrections.csv", keep_default_na=False)
    records = raw.copy()
    for fix in fixes.itertuples():
        mask = ((records["source"] == fix.source) & (records["raw_name"] == fix.raw_name)
                & (records["meaning"] == fix.damaged_meaning))
        records.loc[mask, "meaning"] = fix.corrected_meaning
    return records[records["meaning"].astype(str).str.len() > 0]


def normalize_flower_records(raw, catalog):
    """Attach the canonical flower and color to every raw record."""
    raw = apply_corrections(raw)
    matches = raw["raw_name"].apply(lambda name: match_flower(name, catalog))
    records = raw.copy()
    records["flower"] = [flower for flower, _ in matches]
    records["color"] = [color for _, color in matches]
    records["meaning"] = records["meaning"].str.replace("’", "'").str.strip()
    records["bouquet_suitable"] = records["flower"].notna()
    return records


def build_flower_table(records, catalog, rules):
    """One row per (flower, color). Meanings from every source are kept, conflicts are flagged."""
    usable = records[records["bouquet_suitable"]]
    catalog_by_name = catalog.set_index("flower")
    rows = []
    for (flower, color), group in usable.groupby(["flower", "color"], sort=True):
        phrases, phrase_sources = [], []
        for _, record in group.iterrows():
            for phrase in split_phrases(record["meaning"]):
                if phrase not in phrases:
                    phrases.append(phrase)
                    phrase_sources.append(record["source"])
        text = "; ".join(phrases)
        negative = [p for p in phrases if rules["compiled_negative"].search(p)]
        info = catalog_by_name.loc[flower]
        eras = sorted(set(group["era"]))
        rows.append({
            "name": flower,
            "color": color,
            "scientific_name": info["scientific_name"],
            "role": info["role"],
            "meaning": text,
            "meaning_sources": "|".join(f"{p}@{s}" for p, s in zip(phrases, phrase_sources)),
            "occasion": "|".join(occasions_for(text, rules)),
            "cultural_context": " + ".join(
                {"Victorian": "Victorian English floriography", "Modern": "Modern North American floriography"}[e]
                for e in eras),
            "eras": "|".join(eras),
            "sources": "|".join(sorted(set(group["source"]))),
            "source": "|".join(sorted(set(group["source_url"]))),
            "n_sources": group["source"].nunique(),
            "negative_meanings": "|".join(negative),
            # Positive and negative readings from different sources are kept and flagged.
            "has_conflict": bool(negative) and len(negative) < len(phrases),
            "demo_price_cad": info["demo_price_cad"],
        })
    table = pd.DataFrame(rows)
    table.insert(0, "flower_id", range(1, len(table) + 1))
    return table


def summarize_bouquet_captions(path=RAW_DIR / "bouquet_captions.csv"):
    """Stem counts and species counts from the real bouquet captions."""
    from src.data_collection import parse_bouquet_caption

    captions = pd.read_csv(path)
    parsed = captions["caption"].apply(parse_bouquet_caption)
    return pd.DataFrame({
        "caption": captions["caption"],
        "total_stems": parsed.apply(lambda counts: sum(counts.values())),
        "n_species": parsed.apply(len),
        "species": parsed.apply(lambda counts: "|".join(sorted(counts))),
    })


def run():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    splits = {name: load_goemotions_split(name)[0] for name in ["train", "validation", "test"]}
    report = leakage_report(splits)
    for name, frame in splits.items():
        frame[["id", "text", "labels"]].to_csv(PROCESSED_DIR / f"goemotions_{name}.csv", index=False)
    (PROCESSED_DIR / "goemotions_leakage_report.json").write_text(json.dumps(report, indent=2))

    catalog = load_catalog()
    rules = load_rules()
    raw = pd.read_csv(RAW_DIR / "flower_meanings_raw.csv")
    records = normalize_flower_records(raw, catalog)
    records.to_csv(PROCESSED_DIR / "flower_meaning_records.csv", index=False)
    flowers = build_flower_table(records, catalog, rules)
    flowers.to_csv(PROCESSED_DIR / "flowers.csv", index=False)

    summarize_bouquet_captions().to_csv(PROCESSED_DIR / "bouquet_captions_parsed.csv", index=False)
    return report, records, flowers


if __name__ == "__main__":
    report, records, flowers = run()
    print(json.dumps(report, indent=2))
    print("Raw records matched to bouquet flowers:", int(records["bouquet_suitable"].sum()), "of", len(records))
    print("Flower and color combinations:", len(flowers))
    print("Combinations with a specific color:", int((flowers["color"] != "Any").sum()))
    print("Combinations with conflicting readings:", int(flowers["has_conflict"].sum()))
