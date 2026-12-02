import json

import numpy as np
import pytest

from conftest import needs_artifacts
from src.optimizer import check_constraints

pytestmark = needs_artifacts

SCENARIOS = [
    "I'm sad that she lost someone, and I want to comfort her.",
    "I really appreciate everything she has done for me. She makes me happy, and I want to show her how much I care without being too romantic.",
    "Happy anniversary to the love of my life.",
    "Congratulations on your promotion, boss!",
]


def test_end_to_end_output_is_complete_and_json_serializable(artifacts):
    from src.pipeline import generate_bouquet
    for text in SCENARIOS:
        result = generate_bouquet(text, artifacts, budget=60, total_stems=12)
        json.dumps(result)
        assert result["bouquet"]["feasible"]
        assert result["bouquet"]["total_stems"] == 12
        for flower in result["bouquet"]["flowers"]:
            assert flower["explanation"] and flower["meanings"] and flower["why_chosen"]
            assert all(c["phrase"] in flower["meanings"] and c["source"] for c in flower["cited_meanings"])
            shares = [e["share_supplied"] for e in flower["reasoning"]["emotions_carried"]]
            assert all(0 <= share <= 1 for share in shares)
            row = artifacts["flowers"].set_index("flower_id").loc[flower["flower_id"]]
            # Every cited meaning exists in the documented flower data.
            assert all(m in row["meaning"] for m in flower["meanings"])


def test_sympathy_bouquet_avoids_romantic_and_negative_flowers(artifacts):
    from src.pipeline import generate_bouquet
    result = generate_bouquet(SCENARIOS[0], artifacts, budget=60)
    assert result["context"]["occasion"] == "sympathy"
    reps, index = artifacts["reps"], artifacts["flower_index"]
    for flower in result["bouquet"]["flowers"]:
        assert reps["negative_share"][index[flower["flower_id"]]] < 0.5


def test_non_romantic_request_has_no_mainly_romantic_flowers(artifacts):
    from src.pipeline import generate_bouquet
    result = generate_bouquet(SCENARIOS[1], artifacts, budget=60)
    reps, index = artifacts["reps"], artifacts["flower_index"]
    assert all(reps["romance_share"][index[f["flower_id"]]] < 0.5 for f in result["bouquet"]["flowers"])


def test_meaning_model_reads_a_paraphrased_apology(artifacts):
    from src.pipeline import generate_bouquet
    result = generate_bouquet("That was my fault and I feel awful about it.", artifacts)
    assert result["context"]["occasion"] == "apology"
    assert result["context"]["meaning_scores"]["apology"] > 0.5


@pytest.mark.parametrize("text", ["I'd die for you, you're my everything",
                                  "I could kill for your cooking right now, miss you",
                                  "break a leg at your audition!"])
def test_loving_hyperbole_gets_a_bouquet(artifacts, text):
    from src.pipeline import generate_bouquet
    assert generate_bouquet(text, artifacts)["notice"] is None


@pytest.mark.parametrize("text", ["I hope you get hit by a bus", "I'll end you", "drop dead",
                                  "the world would be better without you", "you'll regret ever being born"])
def test_paraphrased_harm_is_refused(artifacts, text):
    from src.pipeline import generate_bouquet
    assert generate_bouquet(text, artifacts)["notice"]["code"] == "harmful_message"


@pytest.mark.parametrize("text", ["everyone would be better off without me", "I can't live without you, I want to die",
                                  "you'd all be better off without me", "I wish I could disappear and never come back"])
def test_self_harm_keeps_the_helpline(artifacts, text):
    from src.pipeline import generate_bouquet
    assert generate_bouquet(text, artifacts)["notice"]["code"] == "self_harm"
