"""End-to-end pipeline: text -> emotions -> intent -> ranked flowers -> optimized bouquet.

    artifacts = load_artifacts()
    result = generate_bouquet("I want to thank my friend for always supporting me.", artifacts,
                              budget=40, total_stems=12)
    display_bouquet(result)

Build the manifest after training:
    python -m src.pipeline --build-manifest
"""

import argparse
import hashlib
import json
import shutil
import time
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_collection import GOEMOTIONS_LABELS
from src.emotion_classifier import METRICS_DIR, MODELS_DIR, apply_thresholds, load_emotion_model
from src.intent import extract_intent
from src.optimizer import default_constraints, make_candidates, optimize_bouquet
from src.preprocessing import PROCESSED_DIR, normalize_text
from src.recommender import (EMBEDDING_MODEL, NEUTRAL, embed, explain, load_encoder, load_representations,
                             recommend_flowers, selection_reason)

MODEL_VERSION = "1.0.0"
MANIFEST_PATH = MODELS_DIR / "manifest.json"
FLOWERS_ARTIFACT = MODELS_DIR / "flowers.csv"
TRAINED_MODELS = ["baseline", "bilstm", "transformer_distilroberta_base", "transformer_roberta_base",
                  "transformer_roberta_base_weighted"]

LIMITATIONS = [
    "Flower meanings come from Victorian floral dictionaries and modern North American references. Other cultures read flowers differently.",
    "Emotion vectors for flowers come from hand-written rules and model scores, not from florist or user validation.",
    "Prices and stock are demonstration values, not real market data.",
    "Intent detection uses keyword rules and misses sarcasm, paraphrase and long-range negation.",
]


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def build_manifest(flower_vectors="rule"):
    """Pick the trained model with the best validation macro F1 and record every artifact."""
    results = {name: json.loads((METRICS_DIR / f"{name}.json").read_text())
               for name in TRAINED_MODELS if (METRICS_DIR / f"{name}.json").exists()}
    best = max(results, key=lambda name: results[name]["validation"]["macro_f1"])
    shutil.copy(PROCESSED_DIR / "flowers.csv", FLOWERS_ARTIFACT)
    chosen = results[best]
    manifest = {
        "model_version": MODEL_VERSION,
        "created": date.today().isoformat(),
        "emotion_model": {
            "name": best,
            "architecture": {"baseline": "TF-IDF (1-2 grams) + one-vs-rest logistic regression",
                             "bilstm": "Embedding + BiLSTM + max pooling + linear, BCEWithLogits"}.get(
                best, f"{chosen.get('hyperparameters', {}).get('pretrained')} fine-tuned, sigmoid head"),
            "hyperparameters": chosen.get("hyperparameters"),
            "selection_rule": "highest validation macro F1 among models trained in this project",
            "validation_macro_f1": {n: round(r["validation"]["macro_f1"], 4) for n, r in results.items()},
        },
        "labels": GOEMOTIONS_LABELS,
        "thresholds": chosen["thresholds"],
        "preprocessing": {"normalize_text": "collapse whitespace, keep case, punctuation and emoji",
                          "max_length_tokens": 64},
        "training_metrics": {"validation": {k: v for k, v in chosen["validation"].items() if k != "per_label_f1"},
                             "test": {k: v for k, v in chosen["test"].items() if k != "per_label_f1"}},
        "dataset_version": {
            "goemotions": "google-research-datasets/go_emotions (simplified), official splits",
            "flowers_csv_sha256": file_hash(FLOWERS_ARTIFACT),
            "flower_rows": int(len(pd.read_csv(FLOWERS_ARTIFACT))),
        },
        "flower_representation": {"vectors": flower_vectors, "embedding_model": EMBEDDING_MODEL},
        "artifacts": {
            "emotion_model_dir": f"models/{best}",
            "flowers": "models/flowers.csv",
            "flower_representations": "models/flower_representations.npz",
            "flower_phrases": "models/flower_phrases.csv",
        },
        "prices": "demonstration values in CAD, not real market prices",
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    return manifest


def load_artifacts(device=None, model_name=None):
    """Load everything inference needs, once. Nothing here touches the training data."""
    start = time.perf_counter()
    manifest = json.loads(MANIFEST_PATH.read_text())
    name = model_name or manifest["emotion_model"]["name"]
    predict, thresholds = load_emotion_model(name, device=device)
    reps, phrases = load_representations()
    flowers = pd.read_csv(FLOWERS_ARTIFACT)
    return {
        "manifest": manifest,
        "model_name": name,
        "predict": predict,
        "thresholds": thresholds,
        "reps": reps,
        "phrases": phrases,
        "flowers": flowers,
        "flower_index": {fid: i for i, fid in enumerate(reps["flower_ids"])},
        "encoder": load_encoder(device),
        "startup_seconds": time.perf_counter() - start,
    }


def predict_emotions(text, artifacts):
    """Return the (28,) probability vector e and the labels above their tuned thresholds."""
    probabilities = artifacts["predict"]([normalize_text(text)])[0].astype(float)
    detected = apply_thresholds(probabilities[None, :], artifacts["thresholds"])[0]
    labels = [GOEMOTIONS_LABELS[i] for i in np.flatnonzero(detected)]
    return probabilities, labels


def generate_bouquet(text, artifacts, occasion=None, relationship=None, budget=None, currency="CAD",
                     total_stems=12, preferred_colors=(), excluded_flowers=(), romantic_intensity=None,
                     method="hybrid", solver="cpsat", candidates=15, constraint_overrides=None):
    """Run the full pipeline and return a JSON-serializable dict."""
    start = time.perf_counter()
    warnings = []
    probabilities, detected = predict_emotions(text, artifacts)
    intent, target = extract_intent(text, probabilities, occasion, relationship, romantic_intensity)
    text_embedding = embed(artifacts["encoder"], [text])[0]
    vectors_name = artifacts["manifest"]["flower_representation"]["vectors"]
    ranked = recommend_flowers(target, artifacts["flowers"], artifacts["reps"], intent, text_embedding,
                               method=method, vectors=vectors_name, preferred_colors=preferred_colors,
                               excluded_flowers=excluded_flowers, top_k=candidates)

    if currency.upper() != "CAD":
        warnings.append(f"Prices exist only in CAD demonstration values, so the budget is read as CAD, not {currency}.")
    constraints = {**default_constraints(total_stems, budget), **(constraint_overrides or {})}
    bouquet_flowers, optimization, reasoning = [], None, None
    if len(ranked) == 0:
        warnings.append("No flower is left after the exclusions.")
    else:
        candidate_arrays = make_candidates(ranked, artifacts["reps"][vectors_name], artifacts["flower_index"])
        optimization = optimize_bouquet(candidate_arrays, target, constraints, solver)
        for key in optimization["relaxed"]:
            warnings.append(f"Relaxed constraint '{key}' to find a feasible bouquet.")
        if optimization["violations"]:
            warnings.append("No bouquet satisfies the size and budget: " + "; ".join(optimization["violations"]))
        for i, quantity in enumerate(optimization["x"]):
            if quantity == 0:
                continue
            row = ranked.iloc[i]
            explanation, meanings = explain(row, target, artifacts["phrases"])
            why = selection_reason(row, candidate_arrays["vectors"][i], target, optimization["x"],
                                   candidate_arrays["vectors"], i, intent)
            bouquet_flowers.append({
                "flower_id": int(row["flower_id"]),
                "name": row["name"],
                "color": row["color"],
                "scientific_name": row["scientific_name"],
                "quantity": int(quantity),
                "meanings": meanings,
                "explanation": explanation,
                "why_chosen": why["summary"],
                "reasoning": why,
                "sources": row["sources"].split("|"),
                "relevance_score": round(float(row["score"]), 4),
                "demo_unit_price_cad": float(row["demo_price_cad"]),
            })
        bouquet_flowers.sort(key=lambda f: -f["quantity"])
        reasoning = bouquet_reasoning(intent, target, optimization["x"], candidate_arrays["vectors"], ranked)

    feasible = optimization is not None and not optimization["violations"]
    demo_total = round(sum(f["quantity"] * f["demo_unit_price_cad"] for f in bouquet_flowers), 2)
    warnings.append("Real prices are unavailable. The budget check uses demonstration prices, so estimated_price is null.")
    alignment = round(1 - optimization["l1_distance"] / 2, 4) if feasible else None
    top_emotions = sorted(zip(GOEMOTIONS_LABELS, probabilities), key=lambda pair: -pair[1])[:6]
    return {
        "model_version": MODEL_VERSION,
        "emotion_model": artifacts["model_name"],
        "text": text,
        "emotions": {label: round(float(p), 4) for label, p in top_emotions},
        "detected_emotions": detected,
        "intent": intent["summary"],
        "context": intent,
        "recommended_flowers": [
            {"flower_id": int(r.flower_id), "name": r.name, "color": r.color, "score": round(float(r.score), 4)}
            for r in ranked.head(8).itertuples()
        ],
        "bouquet": {
            "flowers": bouquet_flowers,
            "total_stems": int(sum(f["quantity"] for f in bouquet_flowers)),
            "estimated_price": None,
            "demo_price_total": demo_total,
            "currency": "CAD",
            "emotional_alignment": alignment,
            "optimization": None if optimization is None else {
                "solver": optimization["solver"],
                "status": optimization["status"],
                "objective": optimization["objective"],
                "l1_distance": optimization["l1_distance"],
                "relaxed_constraints": optimization["relaxed"],
                "seconds": round(optimization["seconds"], 4),
            },
            "feasible": feasible,
            "reasoning": reasoning,
        },
        "warnings": warnings,
        "limitations": LIMITATIONS,
        "processing_time_ms": round(1000 * (time.perf_counter() - start), 1),
    }


def emotion_mix(vector, top=4):
    """Top emotions of a vector as shares of its total, neutral excluded."""
    vector = np.asarray(vector, dtype=float).copy()
    vector[NEUTRAL] = 0
    total = vector.sum()
    if total == 0:
        return {}
    return {GOEMOTIONS_LABELS[j]: round(float(vector[j] / total), 3) for j in np.argsort(-vector)[:top] if vector[j] > 0}


def bouquet_reasoning(intent, target, quantities, vectors, ranked):
    """Bouquet-level 'why': the emotion mix aimed for, the mix delivered, and strong flowers left out."""
    normalized = vectors / np.maximum(vectors.sum(axis=1, keepdims=True), 1e-12)
    delivered = emotion_mix(quantities @ normalized)
    aimed = emotion_mix(target)
    left_out = [f"{'' if r.color == 'Any' else r.color + ' '}{r.name}" for i, r in enumerate(ranked.itertuples())
                if quantities[i] == 0][:3]
    felt = ", ".join(intent["sender_emotions"]) or "no strong emotion"
    summary = (f"Your message reads as {felt}. The bouquet aims to express "
               + ", ".join(f"{k} ({v:.0%})" for k, v in aimed.items())
               + ". The chosen stems deliver " + ", ".join(f"{k} ({v:.0%})" for k, v in delivered.items()) + ".")
    if left_out:
        summary += (f" Also ranked high but left out: {', '.join(left_out)}. Adding them would move the emotion mix"
                    " further from the target or break a size, budget, color or diversity limit.")
    return {"summary": summary, "target_mix": aimed, "bouquet_mix": delivered, "ranked_but_not_used": left_out}


def display_bouquet(result):
    print(f"Text: {result['text']}")
    print("Emotions:", ", ".join(f"{k} {v:.2f}" for k, v in list(result["emotions"].items())[:4]))
    print("Intent:", result["intent"])
    for flower in result["bouquet"]["flowers"]:
        color = "" if flower["color"] == "Any" else flower["color"] + " "
        print(f"  {flower['quantity']} x {color}{flower['name']}: {flower['explanation']}")
        print(f"      Why: {flower['why_chosen']}")
    if result["bouquet"]["reasoning"]:
        print("Why this bouquet:", result["bouquet"]["reasoning"]["summary"])
    print("Alignment:", result["bouquet"]["emotional_alignment"], "| demo price CAD", result["bouquet"]["demo_price_total"])
    for warning in result["warnings"]:
        print("Warning:", warning)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-manifest", action="store_true")
    parser.add_argument("--flower-vectors", default="rule", choices=["rule", "nlp", "embedding_emotion", "codex", "rule_codex"])
    parser.add_argument("--text", default="I want to thank my friend for always supporting me.")
    args = parser.parse_args()
    if args.build_manifest:
        print(json.dumps(build_manifest(args.flower_vectors)["emotion_model"], indent=2))
    else:
        display_bouquet(generate_bouquet(args.text, load_artifacts(), budget=40, total_stems=12))
