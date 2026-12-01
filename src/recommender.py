"""Flower emotion vectors and flower ranking.

Each flower and color combination i gets an emotion vector f_i in [0, 1]^28 with the same label
order as the classifier. Three ways to build f_i:

    A. rules:     regex rules from data/raw/manual/symbolism_rules.json
    B. nlp:       the trained emotion classifier applied to each documented meaning
    C. embedding: sentence-embedding similarity between meanings and emotion descriptions
    D. codex:     labels Codex proposed offline for each meaning phrase (never called at inference)

Ranking uses the cosine similarity s_i = e.f_i / (|e| |f_i|) between the target vector e and f_i,
optionally mixed with semantic and occasion scores.

Build the precomputed flower artifacts with:
    python -m src.recommender
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_collection import GOEMOTIONS_LABELS
from src.preprocessing import MANUAL_DIR, PROCESSED_DIR, load_rules

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
ARTIFACT_PATH = MODELS_DIR / "flower_representations.npz"
PHRASES_PATH = MODELS_DIR / "flower_phrases.csv"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NEUTRAL = GOEMOTIONS_LABELS.index("neutral")

SOURCE_NAMES = {
    "greenaway_1884": "Greenaway (1884)", "dumont_1852": "Dumont (1852)", "iastate": "Iowa State Extension",
    "almanac": "Old Farmer's Almanac", "clemson": "Clemson HGIC", "saf": "Society of American Florists",
    "illinois": "Illinois Extension",
}
VICTORIAN_SOURCES = {"greenaway_1884", "dumont_1852"}


def cosine(a, b):
    """Cosine similarity that returns 0 when either vector is all zeros."""
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm > 0 else 0.0


def cosine_matrix(target, matrix):
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(target)
    return np.divide(matrix @ target, norms, out=np.zeros(len(matrix)), where=norms > 0)


def phrase_table(flowers, rules):
    """One row per documented meaning phrase, with the weight of its source era."""
    rows = []
    for _, flower in flowers.iterrows():
        for item in flower["meaning_sources"].split("|"):
            phrase, source = item.rsplit("@", 1)
            era = "Victorian" if source in VICTORIAN_SOURCES else "Modern"
            rows.append({"flower_id": flower["flower_id"], "phrase": phrase, "source": source,
                         "weight": rules["era_weight"][era]})
    return pd.DataFrame(rows)


def rule_vector(phrase, rules):
    """Apply the ordered regex rules to one phrase. Unmatched phrases count as neutral."""
    vector = np.zeros(len(GOEMOTIONS_LABELS))
    text = phrase.lower()
    for pattern, weights in rules["compiled_emotions"]:
        if pattern.search(text):
            for label, weight in weights.items():
                index = GOEMOTIONS_LABELS.index(label)
                vector[index] = max(vector[index], weight)
            text = pattern.sub(" ", text)
    if vector.sum() == 0:
        vector[NEUTRAL] = 1.0
    return vector


def aggregate(phrases, phrase_vectors, flower_ids):
    """f_i = weighted mean of the phrase vectors of flower i (weights favor modern sources)."""
    out = np.zeros((len(flower_ids), phrase_vectors.shape[1]))
    for row, flower_id in enumerate(flower_ids):
        mask = (phrases["flower_id"] == flower_id).to_numpy()
        weights = phrases.loc[mask, "weight"].to_numpy()
        out[row] = weights @ phrase_vectors[mask] / weights.sum()
    return out


def share(phrases, pattern, flower_ids):
    """Weighted share of a flower's phrases that match a regex."""
    hits = phrases["phrase"].apply(lambda p: bool(pattern.search(p))).to_numpy() * phrases["weight"].to_numpy()
    totals = phrases.groupby("flower_id")["weight"].sum()
    sums = pd.Series(hits, index=phrases.index).groupby(phrases["flower_id"]).sum()
    return np.array([sums[i] / totals[i] for i in flower_ids])


CODEX_LABELS_PATH = MANUAL_DIR / "codex_phrase_labels.csv"


def codex_phrase_vectors(phrases):
    """Phrase vectors from labels Codex proposed offline (data/raw/manual/codex_phrase_labels.csv).

    Codex saw only the meaning phrases, never flower names, and never runs at inference time.
    """
    labels = pd.read_csv(CODEX_LABELS_PATH).set_index("phrase")["labels"].to_dict()
    vectors = np.zeros((len(phrases), len(GOEMOTIONS_LABELS)))
    for row, phrase in enumerate(phrases):
        for item in labels.get(phrase, "neutral:1").split("|"):
            label, weight = item.split(":")
            vectors[row, GOEMOTIONS_LABELS.index(label)] = float(weight)
    return vectors


def load_encoder(device=None):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBEDDING_MODEL, device=device)


def embed(encoder, texts):
    return encoder.encode(list(texts), normalize_embeddings=True, batch_size=64, show_progress_bar=False)


def build_representations(flowers, emotion_predict=None, encoder=None):
    """Compute every flower representation once. Inference only loads the saved arrays."""
    rules = load_rules()
    phrases = phrase_table(flowers, rules)
    flower_ids = flowers["flower_id"].to_numpy()

    rule_phrase_vectors = np.stack([rule_vector(p, rules) for p in phrases["phrase"]])
    result = {
        "flower_ids": flower_ids,
        "rule": aggregate(phrases, rule_phrase_vectors, flower_ids),
        "negative_share": share(phrases, rules["compiled_negative"], flower_ids),
        "grief_share": share(phrases, rules["compiled_grief"], flower_ids),
        "romance_share": share(phrases, rules["compiled_occasions"]["romance"], flower_ids),
    }
    if CODEX_LABELS_PATH.exists():
        result["codex"] = aggregate(phrases, codex_phrase_vectors(phrases["phrase"]), flower_ids)
        # Average of two independent annotators: the project author's rules and Codex.
        result["rule_codex"] = (result["rule"] + result["codex"]) / 2
    if emotion_predict is not None:
        nlp_phrase_vectors = emotion_predict(phrases["phrase"].tolist())
        result["nlp"] = aggregate(phrases, nlp_phrase_vectors, flower_ids)
    if encoder is not None:
        phrase_embeddings = embed(encoder, phrases["phrase"])
        flower_embeddings = aggregate(phrases, phrase_embeddings, flower_ids)
        flower_embeddings /= np.linalg.norm(flower_embeddings, axis=1, keepdims=True)
        descriptions = json.loads((MANUAL_DIR / "emotion_descriptions.json").read_text())
        emotion_embeddings = embed(encoder, [descriptions[label] for label in GOEMOTIONS_LABELS])
        similarity = np.clip(flower_embeddings @ emotion_embeddings.T, 0, None)
        result["embedding"] = flower_embeddings
        result["embedding_emotion"] = similarity / similarity.max(axis=1, keepdims=True)
        result["emotion_embeddings"] = emotion_embeddings

    phrases["rule_labels"] = [
        "|".join(GOEMOTIONS_LABELS[j] for j in np.flatnonzero(v) if j != NEUTRAL) for v in rule_phrase_vectors
    ]
    return result, phrases


def save_representations(result, phrases):
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(ARTIFACT_PATH, **result)
    phrases.to_csv(PHRASES_PATH, index=False)


def load_representations():
    data = np.load(ARTIFACT_PATH)
    return {key: data[key] for key in data.files}, pd.read_csv(PHRASES_PATH)


# Ranking

DEFAULT_WEIGHTS = {"emotion": 0.5, "semantic": 0.3, "occasion": 0.2}


def recommend_flowers(target, flowers, reps, intent=None, text_embedding=None, method="hybrid",
                      vectors="rule", weights=None, preferred_colors=(), excluded_flowers=(), top_k=10):
    """Rank flowers for a target emotion vector. Returns a DataFrame sorted by score.

    method: 'emotion' (cosine on emotion vectors), 'euclidean', 'semantic' (text embedding vs
    meaning embedding), 'occasion' (tag match only) or 'hybrid' (weighted mix of the three scores).
    """
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    intent = intent or {}
    target = np.asarray(target, dtype=float).copy()
    target[NEUTRAL] = 0.0
    flower_vectors = reps[vectors].copy()
    flower_vectors[:, NEUTRAL] = 0.0

    table = flowers.set_index("flower_id").loc[reps["flower_ids"]].reset_index()
    table["emotion_score"] = cosine_matrix(target, flower_vectors)
    distance = np.linalg.norm(flower_vectors / np.maximum(flower_vectors.sum(1, keepdims=True), 1e-9)
                              - target / max(target.sum(), 1e-9), axis=1)
    table["euclidean_score"] = 1.0 / (1.0 + distance)
    table["semantic_score"] = (reps["embedding"] @ text_embedding) if text_embedding is not None else 0.0
    wanted_tags = set(intent.get("flower_occasion_tags", []))
    table["occasion_score"] = table["occasion"].fillna("").apply(
        lambda tags: float(bool(wanted_tags & set(tags.split("|")))) if wanted_tags else 0.0)

    if method == "hybrid":
        score = (weights["emotion"] * table["emotion_score"] + weights["semantic"] * table["semantic_score"]
                 + weights["occasion"] * table["occasion_score"])
    else:
        score = table[f"{method}_score"].copy()

    # Penalties keep the bouquet from saying something the sender does not mean.
    score -= 0.5 * reps["negative_share"]
    if intent.get("occasion") != "sympathy":
        score -= 0.4 * reps["grief_share"]
    excluded = np.zeros(len(table), dtype=bool)
    if intent.get("romantic_intensity") == "low":
        excluded |= reps["romance_share"] >= 0.5
        score -= 0.3 * reps["romance_share"]
    if preferred_colors:
        preferred = {c.lower() for c in preferred_colors}
        score += 0.1 * table["color"].str.lower().isin(preferred)
    if excluded_flowers:
        blocked = {name.lower() for name in excluded_flowers}
        excluded |= table["name"].str.lower().isin(blocked).to_numpy()
    table["score"] = score
    table["romance_share"] = reps["romance_share"]
    table["negative_share"] = reps["negative_share"]
    return table[~excluded].sort_values("score", ascending=False).head(top_k).reset_index(drop=True)


def explain(flower_row, target, phrases, max_phrases=3):
    """Ground the explanation in the documented meanings that match the target emotions."""
    weight_of = dict(zip(GOEMOTIONS_LABELS, np.asarray(target, dtype=float)))
    rows = phrases[phrases["flower_id"] == flower_row["flower_id"]].drop_duplicates("phrase").copy()
    # Phrases whose emotions carry the most target weight come first.
    rows["relevance"] = rows["rule_labels"].fillna("").apply(
        lambda labels: sum(weight_of.get(label, 0.0) for label in labels.split("|") if label))
    chosen = rows.sort_values(["relevance", "weight"], ascending=False, kind="stable").head(max_phrases)
    cited = "; ".join(f"'{r.phrase}' ({SOURCE_NAMES.get(r.source, r.source)})" for r in chosen.itertuples())
    color = "" if flower_row["color"] == "Any" else f"{flower_row['color'].lower()} "
    text = f"{color}{flower_row['name'].lower()} is documented as {cited}."
    if isinstance(flower_row.get("negative_meanings"), str) and flower_row["negative_meanings"]:
        text += f" Some sources also list '{flower_row['negative_meanings'].split('|')[0]}'."
    return text[0].upper() + text[1:], chosen["phrase"].tolist()


ROLE_TEXT = {"focal": "a focal flower, the visual center of the bouquet",
             "secondary": "a secondary flower that supports the focal blooms",
             "filler": "a filler flower that adds volume between larger blooms",
             "greenery": "greenery that frames the flowers"}


def selection_reason(flower_row, flower_vector, target, quantities, vectors, index, intent=None):
    """Explain why the optimizer chose this flower and this many stems.

    quantities and vectors cover the whole bouquet; index is this flower's position in them.
    The share of emotion j supplied by flower i is x_i f_ij / sum_k x_k f_kj on L1-normalized vectors.
    """
    intent = intent or {}
    target = np.asarray(target, dtype=float).copy()
    target[NEUTRAL] = 0
    target = target / target.sum() if target.sum() > 0 else target
    normalized = vectors / np.maximum(vectors.sum(axis=1, keepdims=True), 1e-12)
    normalized[:, NEUTRAL] = 0
    bouquet_mass = quantities @ normalized
    own_mass = quantities[index] * normalized[index]
    contribution = target * normalized[index]

    carried = [j for j in np.argsort(-contribution)[:3] if contribution[j] > 0.01]
    emotions = [{"emotion": GOEMOTIONS_LABELS[j],
                 "target_weight": round(float(target[j]), 3),
                 "share_supplied": round(float(own_mass[j] / bouquet_mass[j]), 3) if bouquet_mass[j] > 0 else 0.0}
                for j in carried]

    wanted_tags = set(intent.get("flower_occasion_tags", []))
    flower_tags = set(str(flower_row.get("occasion") or "").split("|")) - {""}
    occasion_match = sorted(wanted_tags & flower_tags)
    role = flower_row.get("role", "secondary")
    total = int(quantities.sum())
    share = quantities[index] / total if total else 0.0

    parts = []
    if emotions:
        named = ", ".join(f"{e['emotion']} ({e['share_supplied']:.0%} of the bouquet's {e['emotion']})" for e in emotions)
        parts.append(f"Carries your intended {named}.")
    if occasion_match:
        tags = [t.replace("_", " ") for t in occasion_match]
        named = tags[0] if len(tags) == 1 else ", ".join(tags[:-1]) + " and " + tags[-1]
        parts.append(f"Its documented meanings fit {named} occasions.")
    parts.append(f"Serves as {ROLE_TEXT.get(role, role)}.")
    if share >= 0.34:
        parts.append(f"Gets {quantities[index]} of {total} stems because it matches the main emotions most closely.")
    elif quantities[index] == 1:
        parts.append("One stem adds its meaning without shifting the bouquet's balance.")
    else:
        parts.append(f"{quantities[index]} stems balance its emotions against the rest of the bouquet.")
    if flower_row.get("has_conflict"):
        parts.append("Some sources also give a less positive reading, named in the explanation.")
    return {
        "summary": " ".join(parts),
        "emotions_carried": emotions,
        "occasion_match": occasion_match,
        "role": role,
        "stem_share": round(float(share), 3),
        "ranking": {key: round(float(flower_row[key]), 4)
                    for key in ["score", "emotion_score", "semantic_score", "occasion_score"] if key in flower_row},
    }


def main():
    from src.emotion_classifier import load_emotion_model

    flowers = pd.read_csv(PROCESSED_DIR / "flowers.csv")
    manifest = json.loads((MODELS_DIR / "manifest.json").read_text())
    predict, _ = load_emotion_model(manifest["emotion_model"]["name"])
    result, phrases = build_representations(flowers, emotion_predict=predict, encoder=load_encoder())
    save_representations(result, phrases)
    print("Saved", ARTIFACT_PATH, {k: v.shape for k, v in result.items()})


if __name__ == "__main__":
    main()
