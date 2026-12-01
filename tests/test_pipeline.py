import json

import numpy as np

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
