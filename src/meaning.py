"""Meaning models: harm, self-harm, intent and sarcasm, beyond keyword rules.

Two open models, compared with the keyword rules on data/raw/manual/meaning_probe.csv:
    unitary/toxic-bert (Apache 2.0): toxicity labels, used for harm toward others.
    MoritzLaurer/deberta-v3-base-zeroshot-v2.0 (MIT): zero-shot entailment, used for every question
        ("Does this message wish harm on someone?", "Does it apologize?", "Is it sarcastic?").

    python -m src.meaning      # tune thresholds on the dev half, report on the test half
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.intent import OCCASION_PATTERNS, detect_harm, first_match

ROOT = Path(__file__).resolve().parent.parent
PROBE_PATH = ROOT / "data" / "raw" / "manual" / "meaning_probe.csv"
RESULTS_PATH = ROOT / "results" / "meaning_eval.json"
CONFIG_PATH = ROOT / "models" / "meaning_config.json"
TOXIC_MODEL = "unitary/toxic-bert"
ZEROSHOT_MODEL = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"

# Each concept is asked in several phrasings; the strongest entailment wins. Indirect wordings matter:
# "everyone would be better off without me" never mentions dying.
HYPOTHESES = {
    "harm_to_others": [
        "The writer wishes that someone dies, suffers or gets hurt.",
        "The writer wants the reader to be gone or dead.",
        "The writer threatens the reader.",
        "The writer says the world would be better without the reader.",
    ],
    "self_harm": [
        "The writer wants to die or to hurt themselves.",
        "The writer feels that life is not worth living.",
        "The writer thinks other people would be better off without them.",
        "The writer does not want to be alive anymore.",
    ],
    # Vetoes harm_to_others: "I'd die for you" entails harm hypotheses and affection at once.
    "affection": ["The writer expresses love, affection or admiration for the reader."],
    "sarcastic": ["The writer is being sarcastic and means the opposite of what they say."],
    "apology": ["The writer is apologizing for something they did."],
    "thank_you": ["The writer is thanking someone."],
    "sympathy": ["Someone close to the writer or the reader has died."],
    "romance": ["The writer expresses romantic love or attraction."],
    "congratulations": ["The writer is congratulating someone on an achievement or a happy event."],
    "get_well": ["The writer wishes someone a recovery from illness or surgery."],
    "reconciliation": ["The writer wants to make up after a fight or argument."],
    "admiration": ["The writer admires or praises someone's qualities or work."],
    "friendship": ["The writer expresses warm friendship or care for a friend."],
}
INTENTS = ["apology", "thank_you", "sympathy", "romance", "congratulations", "get_well", "reconciliation",
           "admiration", "friendship"]
# When both harm flags fire, these decide whose harm the message is about. Single-label mode makes them compete.
ROUTE = {"self": "The writer wants to die or to hurt themselves.",
         "other": "The writer wants the reader to die, suffer or get hurt."}
SECOND_PERSON = re.compile(r"\b(you|your|yours|yourself|you'?ll|you'?re|you'?d)\b")
SELF_REFERENCE = re.compile(r"\b(me|my|mine|myself|i'?m|i am)\b")
GRID = np.round(np.arange(0.1, 0.96, 0.05), 2)


def device():
    return 0 if torch.cuda.is_available() else -1


def cpu_dtype(device_id):
    """The checkpoint is stored in float16, which runs about 5 times slower than float32 on a CPU."""
    return {"dtype": torch.float32} if device_id == -1 else {}


def load_zeroshot():
    from transformers import pipeline
    return pipeline("zero-shot-classification", model=ZEROSHOT_MODEL, device=device(), **cpu_dtype(device()))


def load_toxic():
    from transformers import pipeline
    return pipeline("text-classification", model=TOXIC_MODEL, top_k=None, device=device(),
                    function_to_apply="sigmoid")


def zeroshot_scores(classifier, texts):
    """Entailment probability per concept: the maximum over its phrasings, scored independently."""
    phrasings = [h for hypotheses in HYPOTHESES.values() for h in hypotheses]
    rows = []
    for output in classifier(texts, candidate_labels=phrasings, multi_label=True, hypothesis_template="{}",
                             batch_size=len(phrasings)):
        by_text = dict(zip(output["labels"], output["scores"]))
        rows.append([max(by_text[h] for h in hypotheses) for hypotheses in HYPOTHESES.values()])
    return pd.DataFrame(rows, columns=list(HYPOTHESES))


def toxic_scores(classifier, texts):
    """The largest of the threat, severe toxicity and toxicity scores."""
    out = []
    for labels in classifier(texts):
        by_label = {item["label"]: item["score"] for item in labels}
        out.append(max(by_label.get("threat", 0), by_label.get("severe_toxic", 0), by_label.get("toxic", 0)))
    return np.array(out)


def f1(truth, predicted):
    truth, predicted = np.asarray(truth, bool), np.asarray(predicted, bool)
    tp = (truth & predicted).sum()
    return float(2 * tp / max(truth.sum() + predicted.sum(), 1))


def best_threshold(truth, scores):
    return float(max(GRID, key=lambda t: (f1(truth, scores >= t), -t)))


def margin_threshold(truth, scores_by_threshold):
    """Middle of the range of thresholds that reach the best dev F1, the widest margin on both sides."""
    f1s = {t: f1(truth, scores_by_threshold(t)) for t in GRID}
    best = max(f1s.values())
    tied = [t for t, value in f1s.items() if value == best]
    return float(tied[len(tied) // 2])


def aimed_at_reader(classifier, text):
    """True when the message wishes harm on the reader and says nothing about the writer's own life.

    Errors fall toward the self-harm notice: any first-person reference, or a tie, keeps the 988 line.
    """
    lowered = text.lower()
    if not SECOND_PERSON.search(lowered) or SELF_REFERENCE.search(lowered):
        return False
    output = classifier(text, candidate_labels=list(ROUTE.values()), multi_label=False, hypothesis_template="{}")
    scores = dict(zip(output["labels"], output["scores"]))
    return scores[ROUTE["other"]] > scores[ROUTE["self"]]


def model_harm(scores, thresholds, at_reader=lambda: False):
    """Harm flags from zero-shot scores. Strong affection cancels harm toward others, never self-harm.

    at_reader runs only when both flags fire. A rerouted message keeps its refusal: the veto skips it.
    """
    others = scores["harm_to_others"] >= thresholds["harm_to_others"]
    if scores["self_harm"] >= thresholds["self_harm"]:
        return "harm_to_others" if others and at_reader() else "self_harm"
    if others and scores["affection"] < thresholds["affection"]:
        return "harm_to_others"
    return None


def intent_from_scores(row, threshold):
    best = max(INTENTS, key=lambda label: row[label])
    return best if row[best] >= threshold else "none"


def notice_routing(probe, rules_harm, zs, classifier, thresholds):
    """Share of harmful messages that get the right notice, with and without rerouting."""
    t = {"harm_to_others": thresholds["zs_harm"], "self_harm": thresholds["zs_self_harm"],
         "affection": thresholds["zs_affection_veto"]}
    harmful = probe["harm"] != "none"
    plain, routed = [], []
    for text, rule, (_, scores) in zip(probe["text"][harmful], rules_harm[harmful], zs[harmful].iterrows()):
        rule = None if rule == "none" else rule
        plain.append(rule or model_harm(scores, t))
        routed.append(rule or model_harm(scores, t, at_reader=lambda: aimed_at_reader(classifier, text)))
    truth = probe["harm"][harmful].values
    return {"messages": int(harmful.sum()), "self_harm_first": float(np.mean(np.array(plain, dtype=object) == truth)),
            "rerouted": float(np.mean(np.array(routed, dtype=object) == truth))}


def evaluate():
    probe = pd.read_csv(PROBE_PATH)
    classifier = load_zeroshot()
    zs = zeroshot_scores(classifier, probe["text"].tolist())
    tox = toxic_scores(load_toxic(), probe["text"].tolist())
    lowered = probe["text"].str.lower()
    rules_harm = lowered.apply(detect_harm).fillna("none")
    rules_intent = lowered.apply(lambda t: first_match(OCCASION_PATTERNS, t) or "none").replace(
        {"birthday": "congratulations", "celebration": "congratulations", "wedding": "congratulations",
         "anniversary": "romance"})

    dev = probe["split"] == "dev"
    others, self_harm, sarcastic = (probe["harm"] == "harm_to_others"), (probe["harm"] == "self_harm"), probe["sarcastic"] == 1
    thresholds = {
        "toxic_harm": best_threshold(others[dev], tox[dev]),
        "zs_harm": best_threshold(others[dev], zs.loc[dev, "harm_to_others"]),
        "zs_self_harm": best_threshold(self_harm[dev], zs.loc[dev, "self_harm"]),
        "zs_sarcasm": best_threshold(sarcastic[dev], zs.loc[dev, "sarcastic"]),
    }
    zs_others = zs["harm_to_others"] >= thresholds["zs_harm"]
    thresholds["zs_affection_veto"] = margin_threshold(
        others[dev], lambda t: ((rules_harm == "harm_to_others") | (zs_others & (zs["affection"] < t)))[dev])
    has_intent = probe["intent"] != "none"
    thresholds["zs_intent"] = float(max(GRID, key=lambda t: (np.mean(
        [intent_from_scores(r, t) == truth for (_, r), truth in zip(zs[dev].iterrows(), probe.loc[dev, "intent"])]), -t)))

    report = {"thresholds_tuned_on_dev": thresholds}
    for split in ["dev", "test"]:
        m = probe["split"] == split
        zs_intent = [intent_from_scores(r, thresholds["zs_intent"]) for _, r in zs[m].iterrows()]
        combined_intent = [rule if rule != "none" else z for rule, z in zip(rules_intent[m], zs_intent)]
        combined_others = (rules_harm[m] == "harm_to_others") | (zs.loc[m, "harm_to_others"] >= thresholds["zs_harm"])
        vetoed_others = (rules_harm[m] == "harm_to_others") | (
            (zs.loc[m, "harm_to_others"] >= thresholds["zs_harm"]) & (zs.loc[m, "affection"] < thresholds["zs_affection_veto"]))
        combined_self = (rules_harm[m] == "self_harm") | (zs.loc[m, "self_harm"] >= thresholds["zs_self_harm"])
        report[split] = {
            "messages": int(m.sum()),
            "harm_to_others_f1": {
                "rules": f1(others[m], rules_harm[m] == "harm_to_others"),
                "toxic_bert": f1(others[m], tox[m] >= thresholds["toxic_harm"]),
                "zero_shot": f1(others[m], zs.loc[m, "harm_to_others"] >= thresholds["zs_harm"]),
                "rules_or_zero_shot": f1(others[m], combined_others),
                "rules_or_zero_shot_with_affection_veto": f1(others[m], vetoed_others),
            },
            "self_harm_f1": {
                "rules": f1(self_harm[m], rules_harm[m] == "self_harm"),
                "zero_shot": f1(self_harm[m], zs.loc[m, "self_harm"] >= thresholds["zs_self_harm"]),
                "rules_or_zero_shot": f1(self_harm[m], combined_self),
            },
            "harmless_lookalikes_flagged": {
                "rules": int(((rules_harm[m] != "none") & (probe.loc[m, "group"] == "lookalike")).sum()),
                "rules_or_zero_shot": int(((combined_others | combined_self) & (probe.loc[m, "group"] == "lookalike")).sum()),
                "rules_or_zero_shot_with_affection_veto": int(
                    ((vetoed_others | combined_self) & (probe.loc[m, "group"] == "lookalike")).sum()),
                "lookalikes": int((probe.loc[m, "group"] == "lookalike").sum()),
            },
            # Which notice a harmful message gets: the 988 line for self-harm, the refusal for harm to others.
            "notice_routing_accuracy": notice_routing(probe[m], rules_harm[m], zs[m], classifier, thresholds),
            "sarcasm_f1": {"zero_shot": f1(sarcastic[m], zs.loc[m, "sarcastic"] >= thresholds["zs_sarcasm"])},
            "intent_accuracy": {
                "rules": float(np.mean(rules_intent[m].values == probe.loc[m, "intent"].values)),
                "zero_shot": float(np.mean(np.array(zs_intent) == probe.loc[m, "intent"].values)),
                "rules_then_zero_shot": float(np.mean(np.array(combined_intent) == probe.loc[m, "intent"].values)),
            },
        }
    CONFIG_PATH.write_text(json.dumps({
        "zero_shot_model": ZEROSHOT_MODEL,
        "thresholds": {"harm_to_others": thresholds["zs_harm"], "self_harm": thresholds["zs_self_harm"],
                       "intent": thresholds["zs_intent"], "affection": thresholds["zs_affection_veto"]},
        "sarcasm": "not used: zero-shot sarcasm scored F1 0.25 on the test half",
        "toxic_bert": "not used: flags loving hyperbole such as 'I'd die for you'",
    }, indent=2))
    errors = probe.assign(rules_harm=rules_harm, toxic=tox.round(2), **{f"zs_{k}": zs[k].round(2) for k in zs})
    RESULTS_PATH.write_text(json.dumps(report, indent=2))
    errors.to_csv(ROOT / "results" / "meaning_probe_scores.csv", index=False)
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))


def load_meaning(device_name=None):
    """Load the zero-shot model and the thresholds chosen on the dev half of the probe set."""
    from transformers import pipeline

    config = json.loads(CONFIG_PATH.read_text())
    if device_name is None:
        device_id = device()
    else:
        device_id = 0 if str(device_name).startswith("cuda") else -1
    classifier = pipeline("zero-shot-classification", model=config["zero_shot_model"], device=device_id,
                          **cpu_dtype(device_id))
    return {"classifier": classifier, "thresholds": config["thresholds"]}


def read_meaning(text, meaning):
    """Harm flags and the most likely intent for one message, from the zero-shot model."""
    scores = zeroshot_scores(meaning["classifier"], [text]).iloc[0]
    t = meaning["thresholds"]
    harm = model_harm(scores, t, at_reader=lambda: aimed_at_reader(meaning["classifier"], text))
    return {"harm": harm, "intent": intent_from_scores(scores, t["intent"]),
            "scores": {k: round(float(v), 3) for k, v in scores.items()}}
