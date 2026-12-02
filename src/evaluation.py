"""Bouquet-level evaluation on the 44 author-written scenarios.

All numbers here are automatic proxy metrics. They are not human judgments. The human rating form
written by export_human_form() has empty rating columns until real participants fill it in.

    python -m src.evaluation
"""

import time

import numpy as np
import pandas as pd

from src.data_collection import GOEMOTIONS_LABELS
from src.intent import extract_intent, vector_from
from src.meaning import read_meaning
from src.optimizer import check_constraints, default_constraints, make_candidates, optimize_bouquet
from src.pipeline import load_artifacts, predict_emotions
from src.preprocessing import MANUAL_DIR
from src.recommender import embed, recommend_flowers

ROOT = MANUAL_DIR.parent.parent.parent
RESULTS_DIR = ROOT / "results"
METHODS = ["random", "rule_based", "emotion", "semantic", "hybrid", "hybrid_greedy", "hybrid_cpsat"]

# Used by the rule-based baseline when no occasion is detected.
EMOTION_TO_TAG = {"gratitude": "thank_you", "love": "romance", "desire": "romance", "caring": "friendship",
                  "remorse": "apology", "joy": "celebration", "excitement": "celebration", "pride": "celebration",
                  "admiration": "admiration", "optimism": "new_beginning", "grief": "sympathy", "sadness": "sympathy"}


def normalized(vector):
    vector = np.clip(np.asarray(vector, dtype=float), 0, None)
    vector[GOEMOTIONS_LABELS.index("neutral")] = 0
    return vector / vector.sum() if vector.sum() > 0 else vector


def even_allocation(n_flowers, total):
    """Split total stems as evenly as possible across n flowers."""
    base = np.full(n_flowers, total // n_flowers)
    base[: total % n_flowers] += 1
    return base


def rule_based_ranking(flowers, reps, intent):
    tags = set(intent["flower_occasion_tags"]) or {EMOTION_TO_TAG[e] for e in intent["intended_message"] if e in EMOTION_TO_TAG}
    table = flowers.set_index("flower_id").loc[reps["flower_ids"]].reset_index()
    table["negative_share"] = reps["negative_share"]
    table["matches"] = table["occasion"].fillna("").apply(lambda t: len(tags & set(t.split("|"))))
    table = table[(table["matches"] > 0) & (table["negative_share"] < 0.5)]
    table["score"] = table["matches"] + 0.1 * table["n_sources"]
    return table.sort_values(["score", "flower_id"], ascending=[False, True]).reset_index(drop=True)


def bouquet_for(method, text, artifacts, rng, total_stems=12, budget=50.0, n_simple=4, overrides=None):
    """Return (chosen flowers, stem counts, constraint dict, intent, seconds)."""
    start = time.perf_counter()
    flowers, reps = artifacts["flowers"], artifacts["reps"]
    vectors = artifacts["manifest"]["flower_representation"]["vectors"]
    probabilities, _ = predict_emotions(text, artifacts)
    meaning = read_meaning(text, artifacts["meaning"]) if artifacts.get("meaning") else None
    intent, target = extract_intent(text, probabilities, meaning=meaning)
    constraints = {**default_constraints(total_stems, budget), **(overrides or {})}

    if method == "random":
        chosen = flowers.sample(n_simple, random_state=int(rng.integers(1 << 30))).reset_index(drop=True)
        chosen["score"] = 0.0
        x = even_allocation(n_simple, total_stems)
    elif method == "rule_based":
        chosen = rule_based_ranking(flowers, reps, intent).head(n_simple)
        x = even_allocation(len(chosen), total_stems) if len(chosen) else np.zeros(0, dtype=int)
    else:
        rank_method = "hybrid" if method.startswith("hybrid") else method
        text_embedding = embed(artifacts["encoder"], [text])[0]
        ranked = recommend_flowers(target, flowers, reps, intent, text_embedding, method=rank_method,
                                   vectors=vectors, top_k=15)
        if method in {"hybrid_greedy", "hybrid_cpsat"}:
            candidates = make_candidates(ranked, reps[vectors], artifacts["flower_index"])
            result = optimize_bouquet(candidates, target, constraints, "greedy" if method == "hybrid_greedy" else "cpsat")
            keep = result["x"] > 0
            chosen, x = ranked[keep].reset_index(drop=True), result["x"][keep]
        else:
            chosen = ranked.head(n_simple).reset_index(drop=True)
            x = even_allocation(len(chosen), total_stems)
    return chosen, x, constraints, intent, time.perf_counter() - start


def score_bouquet(chosen, x, constraints, scenario, artifacts, text_embedding):
    reps, index = artifacts["reps"], artifacts["flower_index"]
    rows = [index[fid] for fid in chosen["flower_id"]]
    N = max(int(x.sum()), 1)
    expected = normalized(vector_from({e: 1.0 for e in scenario["expected_emotions"].split("|")}))
    metrics = {}
    for name in ["rule", "nlp", "embedding_emotion"]:
        bouquet_vector = normalized(x @ np.array([normalized(v) for v in reps[name][rows]])) if len(rows) else np.zeros(len(GOEMOTIONS_LABELS))
        metrics[f"alignment_{name}"] = 1 - np.abs(expected - bouquet_vector).sum() / 2
    tags = set(scenario["expected_flower_tags"].split("|"))
    fits_occasion = chosen["occasion"].fillna("").apply(lambda t: bool(tags & set(t.split("|")))).to_numpy()
    metrics["occasion_fit"] = float(x @ fits_occasion / N)
    metrics["semantic_relevance"] = float(x @ (reps["embedding"][rows] @ text_embedding) / N) if len(rows) else 0.0
    unwanted = reps["negative_share"][rows] >= 0.5
    if not scenario["romantic_ok"]:
        unwanted |= reps["romance_share"][rows] >= 0.5
    metrics["inappropriate_share"] = float(x @ unwanted / N)
    candidates = {
        "price": chosen["demo_price_cad"].to_numpy(dtype=float), "stock": np.full(len(chosen), 24),
        "color": chosen["color"].to_numpy(), "role": chosen["role"].to_numpy(),
    }
    metrics["constraints_met"] = float(len(rows) > 0 and not check_constraints(x, candidates, constraints))
    metrics["distinct_flowers"] = int((x > 0).sum())
    shares = x[x > 0] / N
    metrics["diversity_entropy"] = float(-(shares * np.log(shares)).sum())
    metrics["demo_cost"] = float(x @ candidates["price"])
    return metrics


def evaluate_methods(artifacts, scenarios, seed=42):
    rng = np.random.default_rng(seed)
    rows, bouquets = [], []
    for _, scenario in scenarios.iterrows():
        text_embedding = embed(artifacts["encoder"], [scenario["text"]])[0]
        for method in METHODS:
            chosen, x, constraints, intent, seconds = bouquet_for(method, scenario["text"], artifacts, rng)
            metrics = score_bouquet(chosen, x, constraints, scenario, artifacts, text_embedding)
            rows.append({"scenario_id": scenario["scenario_id"], "category": scenario["category"],
                         "method": method, "seconds": seconds, **metrics})
            bouquets.append({"scenario_id": scenario["scenario_id"], "method": method, "text": scenario["text"],
                             "bouquet": "; ".join(f"{q} {c} {n}".replace(" Any ", " ")
                                                  for q, c, n in zip(x, chosen["color"], chosen["name"]) if q)})
    return pd.DataFrame(rows), pd.DataFrame(bouquets)


def export_human_form(bouquets, seed=42):
    """Blind rating sheet: methods are shuffled and hidden behind letters. Ratings start empty."""
    rng = np.random.default_rng(seed)
    form_rows, key_rows = [], []
    rated = bouquets[bouquets["method"].isin(["random", "rule_based", "hybrid", "hybrid_cpsat"])]
    for scenario_id, group in rated.groupby("scenario_id"):
        group = group.iloc[rng.permutation(len(group))]
        for letter, (_, row) in zip("ABCD", group.iterrows()):
            form_rows.append({"scenario_id": scenario_id, "message": row["text"], "option": letter, "bouquet": row["bouquet"],
                              "emotional_appropriateness_1to5": "", "aesthetic_compatibility_1to5": "",
                              "message_clarity_1to5": "", "personal_preference_1to5": "", "comments": ""})
            key_rows.append({"scenario_id": scenario_id, "option": letter, "method": row["method"]})
    out = RESULTS_DIR / "human_evaluation"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(form_rows).to_csv(out / "rating_form.csv", index=False)
    pd.DataFrame(key_rows).to_csv(out / "answer_key_do_not_share.csv", index=False)


OCCASION_WEIGHT_GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 3.0]


def tune_occasion_weight(artifacts, scenarios, grid=OCCASION_WEIGHT_GRID):
    """Pick mu on the development scenarios: maximize mean NLP alignment + mean occasion fit."""
    rows = []
    for mu in grid:
        for _, scenario in scenarios.iterrows():
            text_embedding = embed(artifacts["encoder"], [scenario["text"]])[0]
            chosen, x, constraints, _, _ = bouquet_for("hybrid_cpsat", scenario["text"], artifacts, None,
                                                       overrides={"occasion_weight": mu})
            metrics = score_bouquet(chosen, x, constraints, scenario, artifacts, text_embedding)
            rows.append({"occasion_weight": mu, "scenario_id": scenario["scenario_id"], **metrics})
    table = pd.DataFrame(rows).groupby("occasion_weight")[
        ["alignment_nlp", "alignment_rule", "occasion_fit", "inappropriate_share", "constraints_met"]].mean()
    table["criterion"] = table["alignment_nlp"] + table["occasion_fit"]
    return table, float(table["criterion"].idxmax())


def main():
    artifacts = load_artifacts()
    scenarios = pd.read_csv(MANUAL_DIR / "evaluation_scenarios.csv")
    results, bouquets = evaluate_methods(artifacts, scenarios)
    results.to_csv(RESULTS_DIR / "bouquet_evaluation.csv", index=False)
    bouquets.to_csv(RESULTS_DIR / "bouquet_examples.csv", index=False)
    export_human_form(bouquets)
    summary = results.drop(columns=["scenario_id", "category"]).groupby("method").mean().loc[METHODS]
    summary.round(3).to_csv(RESULTS_DIR / "bouquet_evaluation_summary.csv")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
