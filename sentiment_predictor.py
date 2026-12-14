"""Prediction logic for the Steam review sentiment app.

Loads the pipeline saved by notebook 3 (TF-IDF + logistic regression) and
turns a typed review into a label, a probability and an explanation.
The model reads the cleaned text and a lightly cleaned copy of the review.
A prediction is "confident" when its probability reaches the level chosen in
notebook 3; below that level the model is still guessing more often.
Kept separate from the app code so it can be tested on its own.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import pandas as pd

from text_preprocessing import clean_text, model_input

ROOT = Path(__file__).parent
MODEL_PATH = ROOT / "models" / "sentiment_model.joblib"
INFO_PATH = ROOT / "models" / "model_info.json"
DEFAULT_CONFIDENCE_LEVEL = 0.9
_level_cache = {}


def confidence_level(path=INFO_PATH):
    """The confidence a prediction needs to count as sure (saved by notebook 3)."""
    path = Path(path)
    if path not in _level_cache:
        try:
            _level_cache[path] = float(load_info(path).get("confidence_level", DEFAULT_CONFIDENCE_LEVEL))
        except (OSError, ValueError):
            _level_cache[path] = DEFAULT_CONFIDENCE_LEVEL
    return _level_cache[path]


@dataclass
class Prediction:
    review: str
    cleaned: str
    sentiment: str                    # "positive", "negative" or "unknown"
    probability_positive: float | None
    confidence: float | None          # probability of the predicted class
    confident: bool | None = None     # True when confidence reaches the chosen level
    contributions: pd.DataFrame = field(default_factory=pd.DataFrame)


def load_model(path=MODEL_PATH):
    return joblib.load(path)


def load_info(path=INFO_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


_FEATURE_NAMES = {}


def feature_names(vectorizer):
    """The vectorizer's term list, built once: rebuilding 1.7 million names took about 1.7 s per review."""
    cached = _FEATURE_NAMES.get(id(vectorizer))
    if cached is None or cached[0] is not vectorizer:
        cached = (vectorizer, vectorizer.get_feature_names_out())
        _FEATURE_NAMES[id(vectorizer)] = cached
    return cached[1]


def predict(model, review, threshold=0.5, level=None):
    """Clean one review and predict its sentiment.

    A review with no usable word after cleaning (for example "!!!") is
    returned as "unknown" instead of being guessed.
    """
    review = "" if review is None else str(review)
    cleaned = clean_text(review)
    if not cleaned:
        return Prediction(review, cleaned, "unknown", None, None)

    vectorizer, classifier = model.steps[0][1], model.steps[-1][1]
    x = vectorizer.transform([model_input(review, cleaned)])
    if x.nnz == 0:        # words exist, but none were seen in training
        return Prediction(review, cleaned, "unknown", None, None)

    p = float(classifier.predict_proba(x)[0, 1])
    sentiment = "positive" if p >= threshold else "negative"
    confidence = p if sentiment == "positive" else 1 - p

    # The same phrase can be seen in both views of the review; its two contributions are added up
    terms = [name.split("__", 1)[-1] for name in feature_names(vectorizer)[x.indices]]
    contributions = (
        pd.DataFrame({"term": terms, "contribution": x.data * classifier.coef_[0][x.indices]})
        .groupby("term", as_index=False, sort=False)["contribution"].sum()
        .sort_values("contribution", key=abs, ascending=False)
        .reset_index(drop=True)
    )
    level = confidence_level() if level is None else level
    return Prediction(review, cleaned, sentiment, p, confidence, bool(confidence >= level), contributions)


def predict_many(model, reviews, threshold=0.5):
    """Predict a list of reviews and return one row per review."""
    rows = []
    for r in reviews:
        result = predict(model, r, threshold)
        rows.append({
            "review": result.review,
            "sentiment": result.sentiment,
            "probability_positive": None if result.probability_positive is None
            else round(result.probability_positive, 3),
            "confident": result.confident,
        })
    return pd.DataFrame(rows, columns=["review", "sentiment", "probability_positive", "confident"])
