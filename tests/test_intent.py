import numpy as np

from src.data_collection import GOEMOTIONS_LABELS
from src.intent import extract_intent, vector_from

I = {label: i for i, label in enumerate(GOEMOTIONS_LABELS)}


def test_sympathy_turns_sadness_into_caring():
    intent, target = extract_intent("I'm sad that she lost someone, and I want to comfort her.", vector_from({"sadness": 0.9}))
    assert intent["occasion"] == "sympathy"
    assert target[I["caring"]] > target[I["sadness"]]
    assert intent["intended_message"][0] == "caring"


def test_low_romance_is_detected_and_damps_love():
    text = "I want to thank her without being too romantic."
    intent, target = extract_intent(text, vector_from({"gratitude": 0.9, "love": 0.6}))
    assert intent["romantic_intensity"] == "low"
    assert target[I["desire"]] == 0


def test_explicit_fields_override_detection():
    intent, _ = extract_intent("Here you go.", np.zeros(28), occasion="birthday", relationship="professional")
    assert intent["occasion"] == "birthday" and intent["relationship"] == "professional"


def test_hostile_emotions_are_not_sent():
    _, target = extract_intent("I am so angry at you.", vector_from({"anger": 0.9}))
    assert target[I["anger"]] == 0
    assert target.sum() > 0


def test_neutral_input_falls_back_to_goodwill():
    _, target = extract_intent("Flowers.", vector_from({"neutral": 1.0}))
    assert target[I["neutral"]] == 0 and target.sum() > 0
