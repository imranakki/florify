import numpy as np
import pandas as pd

from src.intent import vector_from
from src.preprocessing import load_rules
from src.recommender import build_representations, cosine, explain, recommend_flowers, rule_vector
from src.data_collection import GOEMOTIONS_LABELS

FLOWERS = pd.DataFrame([
    {"flower_id": 1, "name": "Rose", "color": "Red", "meaning": "love; passion", "meaning_sources": "love@saf|passion@clemson",
     "occasion": "romance", "sources": "saf|clemson", "negative_meanings": None, "demo_price_cad": 3.5, "role": "focal", "scientific_name": "Rosa"},
    {"flower_id": 2, "name": "Rose", "color": "Pink", "meaning": "gratitude; admiration", "meaning_sources": "gratitude@clemson|admiration@saf",
     "occasion": "thank_you|admiration", "sources": "saf|clemson", "negative_meanings": None, "demo_price_cad": 3.5, "role": "focal", "scientific_name": "Rosa"},
    {"flower_id": 3, "name": "Lily", "color": "Orange", "meaning": "hatred", "meaning_sources": "hatred@iastate",
     "occasion": None, "sources": "iastate", "negative_meanings": "hatred", "demo_price_cad": 4.5, "role": "focal", "scientific_name": "Lilium"},
])


def test_cosine_handles_zero_vectors():
    assert cosine(np.zeros(3), np.ones(3)) == 0.0
    assert abs(cosine(np.ones(3), np.ones(3)) - 1.0) < 1e-9


def test_rule_vector_prefers_specific_phrases():
    rules = load_rules()
    v = rule_vector("decrease of love", rules)
    assert v[GOEMOTIONS_LABELS.index("love")] == 0
    assert v[GOEMOTIONS_LABELS.index("sadness")] > 0
    assert rule_vector("unknown words", rules)[GOEMOTIONS_LABELS.index("neutral")] == 1


def test_gratitude_target_ranks_pink_rose_first_and_penalizes_hatred():
    reps, phrases = build_representations(FLOWERS)
    reps["embedding"] = np.zeros((3, 4))
    target = vector_from({"gratitude": 1.0})
    ranked = recommend_flowers(target, FLOWERS, reps, {}, np.zeros(4), method="emotion")
    assert ranked.iloc[0]["color"] == "Pink"
    assert ranked.iloc[-1]["name"] == "Lily"
    explanation, meanings = explain(ranked.iloc[0], target, phrases)
    assert "gratitude" in meanings and "Clemson" in explanation


def test_low_romance_excludes_romantic_flowers_and_exclusions_apply():
    reps, _ = build_representations(FLOWERS)
    reps["embedding"] = np.zeros((3, 4))
    ranked = recommend_flowers(vector_from({"love": 1.0}), FLOWERS, reps, {"romantic_intensity": "low"}, np.zeros(4), method="emotion")
    assert "Red" not in set(ranked["color"])
    ranked = recommend_flowers(vector_from({"love": 1.0}), FLOWERS, reps, {}, np.zeros(4), excluded_flowers=["rose"])
    assert set(ranked["name"]) == {"Lily"}
