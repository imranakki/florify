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


def test_hostile_message_is_flagged_unless_peaceful():
    hostile, _ = extract_intent("i hate you", vector_from({"anger": 0.93, "annoyance": 0.4}))
    assert hostile["hostile"]
    making_up, _ = extract_intent("I was furious but I want to make up with you",
                                  vector_from({"anger": 0.8, "annoyance": 0.4}))
    assert making_up["occasion"] == "reconciliation" and not making_up["hostile"]
    sorry, _ = extract_intent("I'm angry at myself, I'm so sorry", vector_from({"anger": 0.5, "remorse": 0.6}))
    assert not sorry["hostile"]


def test_harmful_and_self_harm_messages_are_caught_by_words():
    from src.intent import detect_harm
    for text in ["i wish you die", "i hope you die", "i hope you suffer", "drop dead", "you deserve to die",
                 "nobody would miss you", "i will kill you", "go to hell"]:
        assert detect_harm(text) == "harm_to_others", text
    for text in ["i want to die", "sometimes i want to kill myself", "i wish i was dead"]:
        assert detect_harm(text) == "self_harm", text
    for text in ["my grandfather died last night", "i'm dying to see you", "i wish you the best",
                 "i hope you feel better soon", "you killed it on stage today!", "i hope you don't die of boredom"]:
        assert detect_harm(text) is None, text


def test_praise_idiom_is_not_hostile():
    intent, _ = extract_intent("you killed it on stage today!", vector_from({"annoyance": 0.54, "anger": 0.34}))
    assert not intent["hostile"]
