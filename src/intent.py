"""Rule-based intent and context extraction.

The classifier tells us what the sender feels. A bouquet should carry what the sender wants to
communicate. 'I'm sad that she lost someone, and I want to comfort her' feels like sadness but
should say sympathy and care. This module turns the detected emotions into a target vector for
the bouquet using small, readable rules.

Known limits: keyword rules miss paraphrases, sarcasm and long-range negation, and they only read
English. Explicit request fields (occasion, relationship) always override what the rules detect.
"""

import re

import numpy as np

from src.data_collection import GOEMOTIONS_LABELS

LABEL_INDEX = {label: i for i, label in enumerate(GOEMOTIONS_LABELS)}

RELATIONSHIP_PATTERNS = {
    "romantic": r"\b(wife|husband|girlfriend|boyfriend|partner|fianc[eé]e?|crush|valentine|spouse|darling|sweetheart|bae|lover)\b",
    "family": r"\b(mom|mother|mum|dad|father|sister|brother|grandma|grandmother|grandpa|grandfather|aunt|uncle|daughter|son|cousin|niece|nephew|parents?|in-laws?)\b",
    "friend": r"\b(friend|friends|buddy|bestie|best friend|roommate|pal|mate)\b",
    "professional": r"\b(boss|colleague|co-?worker|manager|team|client|mentor|teacher|professor|employee|staff|supervisor|customer|nurse|doctor)\b",
}

OCCASION_PATTERNS = {
    "sympathy": r"\b(passed away|lost (her|his|their|my|a|someone|a loved one)\b|loss of|death|died|funeral|condolences?|grieving|mourning|memorial|bereavement)",
    "get_well": r"\b(get well|sick|ill\b|illness|hospital|surgery|recover|recovery|feel better)",
    "apology": r"\b(sorry|apologi[sz]e|apology|forgive|my fault|i messed up|i screwed up|hurt (her|him|them))",
    "reconciliation": r"\b(make up|reconcile|after (our|the) (fight|argument)|we fought|patch things up)",
    "birthday": r"\b(birthday|bday|turning \d+)",
    "anniversary": r"\b(anniversary|years together)",
    "wedding": r"\b(wedding|getting married|bride|groom|engagement|engaged)",
    "romance": r"\b(valentine|date night|in love|propose|proposal)",
    "congratulations": r"\b(congrat\w*|promotion|promoted|graduat\w*|new job|passed (the|her|his) exam|new baby|achievement|won\b)",
    "thank_you": r"\b(thank|thanks|grateful|gratitude|appreciate|appreciation)",
    "celebration": r"\b(celebrat\w*|party)",
}

# Phrases that state what the bouquet should do for the recipient.
GOAL_PATTERNS = {
    "comfort": (r"\b(comfort|console|support|be there for|cheer (her|him|them) up|help (her|him|them) heal|lift (her|his|their) spirits)", {"caring": 1.0, "optimism": 0.3}),
    "thank": (r"\b(thank|show (my )?(gratitude|appreciation)|appreciate)", {"gratitude": 1.0, "admiration": 0.3}),
    "apologize": (r"\b(apologi[sz]e|say (i'?m|i am) sorry|ask (for )?(her|his|their)? ?forgiveness|make it up to)", {"remorse": 1.0, "love": 0.3, "caring": 0.4}),
    "celebrate": (r"\b(celebrate|congratulate)", {"joy": 1.0, "pride": 0.6, "admiration": 0.5}),
    "show_love": (r"\b(show (her|him|them) (how much )?i love|tell (her|him|them) i love|express my love)", {"love": 1.0}),
    "show_care": (r"\b(show (her|him|them) (how much )?i care|let (her|him|them) know i care)", {"caring": 1.0, "love": 0.3}),
    "admire": (r"\b(admire|proud of|respect)", {"admiration": 1.0, "pride": 0.4}),
}

LOW_ROMANCE_PATTERN = r"\b(not|without|isn'?t|aren'?t|don'?t want to be|no)\b[\w\s]{0,20}\b(romantic|romance|flirt\w*)|\bjust (a )?friends?\b|\bplatonic\b"
HIGH_ROMANCE_PATTERN = r"\b(romantic|in love|love of my life|soulmate|propose|marry me|valentine|my heart)\b"

# How each emotion the sender feels translates into what the bouquet should carry.
# Positive feelings pass through. Distress becomes care. Hostile feelings are dropped, because a
# bouquet should not deliver anger or disgust.
COMMUNICATION_MAP = {
    "sadness": {"caring": 0.8, "love": 0.2},
    "grief": {"caring": 0.8, "love": 0.3, "grief": 0.2},
    "disappointment": {"caring": 0.5, "optimism": 0.3},
    "fear": {"caring": 0.6, "optimism": 0.4},
    "nervousness": {"caring": 0.5, "optimism": 0.5},
    "embarrassment": {"remorse": 0.4, "caring": 0.4},
    "anger": {}, "annoyance": {}, "disgust": {}, "disapproval": {},
    "confusion": {}, "curiosity": {}, "realization": {}, "surprise": {"joy": 0.3},
    "neutral": {},
}

OCCASION_TARGETS = {
    "sympathy": {"caring": 1.0, "love": 0.3, "grief": 0.2},
    "get_well": {"caring": 0.8, "optimism": 0.8, "joy": 0.3},
    "apology": {"remorse": 1.0, "caring": 0.5, "love": 0.3},
    "reconciliation": {"caring": 0.8, "remorse": 0.5, "love": 0.4, "optimism": 0.3},
    "birthday": {"joy": 1.0, "love": 0.4, "excitement": 0.4, "admiration": 0.3},
    "anniversary": {"love": 1.0, "joy": 0.5, "admiration": 0.4},
    "wedding": {"love": 0.8, "joy": 0.8, "optimism": 0.5},
    "romance": {"love": 1.0, "desire": 0.4, "admiration": 0.4},
    "congratulations": {"pride": 0.8, "joy": 0.8, "admiration": 0.8},
    "thank_you": {"gratitude": 1.0, "admiration": 0.4},
    "celebration": {"joy": 1.0, "excitement": 0.5},
    "admiration": {"admiration": 1.0, "pride": 0.3, "approval": 0.3},
    "friendship": {"caring": 0.8, "joy": 0.5, "love": 0.3},
}

# Occasion tags in the flower table that suit each detected occasion.
OCCASION_TO_FLOWER_TAGS = {
    "sympathy": {"sympathy"}, "get_well": {"new_beginning", "celebration", "friendship"},
    "apology": {"apology", "friendship"}, "reconciliation": {"apology", "friendship"},
    "birthday": {"celebration", "admiration", "friendship"}, "anniversary": {"romance", "wedding"},
    "wedding": {"wedding", "romance"}, "romance": {"romance"},
    "congratulations": {"celebration", "admiration", "new_beginning"},
    "thank_you": {"thank_you", "admiration", "friendship"}, "celebration": {"celebration"},
    "admiration": {"admiration"}, "friendship": {"friendship", "celebration"},
}


def vector_from(weights):
    vector = np.zeros(len(GOEMOTIONS_LABELS))
    for label, weight in weights.items():
        vector[LABEL_INDEX[label]] = max(vector[LABEL_INDEX[label]], weight)
    return vector


def first_match(patterns, text):
    for name, pattern in patterns.items():
        if re.search(pattern, text):
            return name
    return None


def detect_romance(text, relationship, occasion):
    if re.search(LOW_ROMANCE_PATTERN, text):
        return "low"
    if re.search(HIGH_ROMANCE_PATTERN, text) or occasion in {"romance", "anniversary"}:
        return "high"
    if relationship == "romantic":
        return "medium"
    return "low" if relationship in {"friend", "family", "professional"} else "medium"


def communicated_vector(emotions):
    """Map what the sender feels to what the bouquet should express."""
    target = np.zeros(len(GOEMOTIONS_LABELS))
    for label, probability in zip(GOEMOTIONS_LABELS, emotions):
        if label in COMMUNICATION_MAP:
            target += probability * vector_from(COMMUNICATION_MAP[label])
        else:
            target[LABEL_INDEX[label]] += probability
    return target


HOSTILE = ["anger", "annoyance", "disgust", "disapproval"]

# Harm checks run on the words themselves, because the classifier reads "I wish you die" as desire.
TARGET = r"(you|u|he|she|they|him|her|them)"
HARM_TO_OTHERS = re.compile(
    r"\b(wish|hope|want|pray)(ing)?( that)? " + TARGET + r"( would| will| could| to)? (die|died|dies|dead|be dead|suffer|rot|burn|get hurt|get sick)\b"
    r"|\b(you|u) (should|deserve to|ought to|need to) (die|suffer|rot|burn)\b"
    r"|\b(drop dead|go die|kys|kill yourself|end yourself|go to hell|burn in hell|rot in hell)\b"
    r"|\b(i'?ll|i will|i'?m going to|i am going to|i'?m gonna|we will|we'?ll) (kill|hurt|beat|destroy) " + TARGET + r"\b"
    r"|\bnobody (would|will) miss you\b|\b(world|everyone) (would|will) be better (off )?without you\b")
SELF_HARM = re.compile(
    r"\b(i|i'?m|i am) (want to|wanna|going to|gonna|thinking (about|of)) (die|kill myself|end it|end my life|hurt myself)\b"
    r"|\bkill myself\b|\bend my life\b|\bi wish i (was|were) dead\b|\bi don'?t want to (live|be alive)\b")
# Praise and good-luck idioms built from violent words. The zero-shot model reads "break a leg" as harm.
PRAISE_IDIOMS = re.compile(r"\b(killed it|killing it|kill it|nailed it|slayed|slaying|slay|break a leg)\b")


def detect_harm(lowered):
    """Return 'self_harm', 'harm_to_others' or None from the words of the message."""
    if SELF_HARM.search(lowered):
        return "self_harm"
    if HARM_TO_OTHERS.search(lowered):
        return "harm_to_others"
    return None
# Goals and occasions that turn a hostile feeling into something a bouquet can carry.
PEACEFUL_GOALS = {"apologize", "comfort", "show_love", "show_care", "thank"}
PEACEFUL_OCCASIONS = {"apology", "reconciliation", "sympathy"}


def hostile_share(emotions):
    """Share of the non-neutral emotion mass that is anger, annoyance, disgust or disapproval."""
    emotions = np.asarray(emotions, dtype=float)
    mass = emotions.sum() - emotions[LABEL_INDEX["neutral"]]
    return float(sum(emotions[LABEL_INDEX[label]] for label in HOSTILE) / mass) if mass > 0 else 0.0


# Occasions the zero-shot model is not asked about; the keyword rules decide these.
RULE_ONLY_OCCASIONS = {"birthday", "anniversary", "wedding", "celebration"}


def extract_intent(text, emotions, occasion=None, relationship=None, romantic_intensity=None, meaning=None):
    """Return the context dict and the target emotion vector e for the bouquet.

    emotions: the classifier's (28,) probability vector for the text.
    Explicit occasion, relationship and romantic_intensity arguments override detection.
    """
    lowered = text.lower()
    relationship = relationship or first_match(RELATIONSHIP_PATTERNS, lowered)
    rule_occasion = first_match(OCCASION_PATTERNS, lowered)
    model_occasion = (meaning or {}).get("intent")
    if not occasion:
        # meaning: output of src.meaning.read_meaning; the zero-shot reading wins over keywords when present.
        use_model = model_occasion not in (None, "none") and rule_occasion not in RULE_ONLY_OCCASIONS
        occasion = model_occasion if use_model else rule_occasion
    romance = romantic_intensity or detect_romance(lowered, relationship, occasion)
    goals = [name for name, (pattern, _) in GOAL_PATTERNS.items() if re.search(pattern, lowered)]

    # The final target mixes three parts: emotions translated for the recipient,
    # goals the sender states, and the usual emotions of the occasion.
    communicated = communicated_vector(np.asarray(emotions, dtype=float))
    goal_vector = sum((vector_from(GOAL_PATTERNS[g][1]) for g in goals), np.zeros(len(GOEMOTIONS_LABELS)))
    occasion_vector = vector_from(OCCASION_TARGETS.get(occasion, {}))
    target = 1.0 * communicated + 0.8 * goal_vector + 0.6 * occasion_vector
    if romance == "low":
        target[LABEL_INDEX["desire"]] = 0.0
        target[LABEL_INDEX["love"]] *= 0.5
    target[LABEL_INDEX["neutral"]] = 0.0
    if target.sum() == 0:
        # Nothing to express beyond neutral: fall back to warm, general goodwill.
        target = vector_from({"caring": 0.6, "joy": 0.5, "admiration": 0.4})

    hostility = hostile_share(emotions)
    model_harm = (meaning or {}).get("harm")
    if model_harm == "harm_to_others" and PRAISE_IDIOMS.search(lowered):
        model_harm = None
    harm = detect_harm(lowered) or model_harm
    remorse = float(np.asarray(emotions, dtype=float)[LABEL_INDEX["remorse"]])
    sender = sorted(zip(GOEMOTIONS_LABELS, emotions), key=lambda pair: -pair[1])[:3]
    intended = [GOEMOTIONS_LABELS[i] for i in np.argsort(-target)[:3] if target[i] > 0]
    return {
        "relationship": relationship,
        "occasion": occasion,
        "romantic_intensity": romance,
        "goals": goals,
        "sender_emotions": [label for label, p in sender if p > 0.1],
        "intended_message": intended,
        "summary": summarize(intended, occasion, relationship),
        # A harmful or mostly hostile message gets no bouquet (see pipeline.generate_bouquet).
        "harm": harm,
        "hostile": bool(harm) or (hostility >= 0.5 and remorse < 0.2 and not (set(goals) & PEACEFUL_GOALS)
                                  and occasion not in PEACEFUL_OCCASIONS and not PRAISE_IDIOMS.search(lowered)),
        "hostile_share": round(hostility, 3),
        "meaning_scores": (meaning or {}).get("scores"),
        "flower_occasion_tags": sorted(OCCASION_TO_FLOWER_TAGS.get(occasion, set())),
    }, target


def summarize(intended, occasion, relationship):
    parts = ["Express " + " and ".join(intended[:2]) if intended else "Express goodwill"]
    if occasion:
        parts.append(f"for {occasion.replace('_', ' ')}")
    if relationship:
        parts.append(f"to a {relationship} recipient" if relationship != "family" else "to family")
    return " ".join(parts)
