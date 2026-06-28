"""
predict.py
----------
Loads the trained model + vectorizer and exposes a single function,
analyze_message(text), used by the Flask app to score a piece of
communication for harassment / abusive content.

Returns a dict:
{
    "category": str,            # predicted class, e.g. "Harassment"
    "is_safe": bool,
    "toxicity_score": float,    # 0-100
    "confidence": float,        # 0-100
    "risk_level": str,          # Low / Moderate / High / Critical
    "highlighted_words": list,  # offensive/trigger words found in text
    "insight_summary": str,     # short AI-style explanation
    "recommendation": str,
}
"""

import os
import re
import string

import joblib
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.pkl")
VECTORIZER_PATH = os.path.join(BASE_DIR, "models", "vectorizer.pkl")

_model = None
_vectorizer = None

# Small curated lexicon used purely for highlighting suspicious words in the
# UI (separate from the ML classifier itself, which works on TF-IDF of the
# full cleaned text). This is intentionally simple/transparent for a
# final-year project demo.
TRIGGER_WORDS = {
    "hate", "kill", "stupid", "idiot", "ugly", "worthless", "loser",
    "shut up", "shutup", "damn", "hell", "crap", "freaking", "pathetic",
    "disgusting", "inferior", "threat", "hurt", "watch out", "regret",
    "sorry", "warning", "block", "report", "secret", "naked", "sexy",
    "kiss", "body", "touch", "racist", "stalk", "follow you", "find you",
    "annoying", "useless", "embarrass", "joke", "dumb", "trash", "garbage",
    "jerk", "creep", "nasty", "disgrace", "fool", "moron",
}

RISK_THRESHOLDS = [
    (85, "Critical"),
    (60, "High"),
    (35, "Moderate"),
    (0, "Low"),
]

RECOMMENDATIONS = {
    "Low": "No significant concern detected. If this was an isolated message, it is generally safe to ignore.",
    "Moderate": "Some concerning language was detected. Consider issuing a polite warning to the sender and keep monitoring.",
    "High": "This message shows strong signs of harassment or abuse. Block the sender and consider reporting them on the platform.",
    "Critical": "Severe abusive or threatening content detected. Notify an administrator or relevant authority and preserve this message as evidence immediately.",
}


def _load():
    global _model, _vectorizer
    if _model is None or _vectorizer is None:
        _model = joblib.load(MODEL_PATH)
        _vectorizer = joblib.load(VECTORIZER_PATH)
    return _model, _vectorizer


def _clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", " ", text)
    return text


def _risk_level_for(score: float) -> str:
    for threshold, label in RISK_THRESHOLDS:
        if score >= threshold:
            return label
    return "Low"


def _find_highlighted_words(original_text: str):
    lowered = original_text.lower()
    found = []
    for w in TRIGGER_WORDS:
        # Use word-boundary matching so "body" doesn't match inside "nobody".
        pattern = r"\b" + re.escape(w) + r"\b"
        if re.search(pattern, lowered):
            found.append(w)
    return sorted(set(found))


def _build_insight(category: str, risk_level: str, highlighted_words: list) -> str:
    if category == "Safe":
        return "This message reads as ordinary, non-abusive communication. No harmful intent was detected by the model."

    word_part = ""
    if highlighted_words:
        sample = ", ".join(f'"{w}"' for w in highlighted_words[:4])
        word_part = f" Flagged terms/phrases include {sample}."

    return (
        f"The communication was classified as {category} with a {risk_level.lower()} risk level. "
        f"The model detected language patterns consistent with this category, such as repeated negative, "
        f"personal, or threatening phrasing.{word_part}"
    )


def analyze_message(text: str) -> dict:
    """Run the full ML inference pipeline on a single message."""
    model, vectorizer = _load()

    cleaned = _clean_text(text)
    vec = vectorizer.transform([cleaned])

    category = model.predict(vec)[0]
    probs = model.predict_proba(vec)[0]
    classes = model.classes_

    # Confidence = probability of the predicted class.
    pred_idx = list(classes).index(category)
    confidence = float(probs[pred_idx]) * 100

    # Toxicity score: probability mass assigned to all non-"Safe" classes.
    if "Safe" in classes:
        safe_idx = list(classes).index("Safe")
        toxicity_score = float(1 - probs[safe_idx]) * 100
    else:
        toxicity_score = float(np.max(probs)) * 100

    is_safe = category == "Safe"
    if is_safe:
        # Even if predicted Safe, scale down toxicity to reflect that the
        # model is confident this is non-abusive, rather than hard-capping.
        toxicity_score = toxicity_score * 0.5

    risk_level = "Low" if is_safe else _risk_level_for(toxicity_score)
    highlighted_words = [] if is_safe else _find_highlighted_words(text)
    insight_summary = _build_insight(category, risk_level, highlighted_words)
    recommendation = RECOMMENDATIONS[risk_level]

    # Per-category probability breakdown (useful for bar/radar charts).
    category_scores = {cls: round(float(p) * 100, 2) for cls, p in zip(classes, probs)}

    return {
        "category": category,
        "is_safe": is_safe,
        "toxicity_score": round(toxicity_score, 2),
        "confidence": round(confidence, 2),
        "risk_level": risk_level,
        "highlighted_words": highlighted_words,
        "insight_summary": insight_summary,
        "recommendation": recommendation,
        "category_scores": category_scores,
    }


if __name__ == "__main__":
    # Quick manual test
    samples = [
        "Hey, are we still meeting for lunch tomorrow?",
        "I will keep messaging you every day until you respond, you can't avoid me.",
        "You're so worthless, nobody wants you around.",
    ]
    for s in samples:
        print(s)
        print(analyze_message(s))
        print("-" * 60)
