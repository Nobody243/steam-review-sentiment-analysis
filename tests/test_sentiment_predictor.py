"""Tests for the prediction logic behind the app (uses the real saved model)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sentiment_predictor import MODEL_PATH, load_info, load_model, predict, predict_many  # noqa: E402

pytestmark = pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained yet")


@pytest.fixture(scope="module")
def model():
    return load_model()


@pytest.mark.parametrize("review", [
    "Absolutely loved it, the story is a masterpiece!",
    "best game ever",
    "10/10 would recommend",
    "gg",
])
def test_clear_positive_reviews(model, review):
    result = predict(model, review)
    assert result.sentiment == "positive"
    assert result.probability_positive >= 0.5


@pytest.mark.parametrize("review", [
    "Crashes every ten minutes. Refunded. Do NOT buy this broken mess.",
    "not worth the money",
    "boring waste of time",
    "trash",
])
def test_clear_negative_reviews(model, review):
    result = predict(model, review)
    assert result.sentiment == "negative"
    assert result.probability_positive < 0.5


def test_negation_flips_the_prediction(model):
    assert predict(model, "this game is fun").sentiment == "positive"
    assert predict(model, "this game is not fun").sentiment == "negative"


@pytest.mark.parametrize("review", ["", "   ", "!!!", "12345", None, "zxqvwkjh"])
def test_reviews_without_known_words_are_unknown(model, review):
    result = predict(model, review)
    assert result.sentiment == "unknown"
    assert result.probability_positive is None
    assert result.contributions.empty


def test_confidence_is_probability_of_predicted_class(model):
    result = predict(model, "not worth the money")
    assert result.confidence == pytest.approx(1 - result.probability_positive)
    assert 0.5 <= result.confidence <= 1


def test_contributions_explain_the_prediction(model):
    result = predict(model, "not worth the money")
    assert "not worth" in set(result.contributions["term"])
    # strongest contribution comes first and points the same way as the prediction
    assert result.contributions["contribution"].iloc[0] < 0
    magnitudes = result.contributions["contribution"].abs().tolist()
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_threshold_changes_the_label_not_the_probability(model):
    low, high = predict(model, "it is okay", threshold=0.01), predict(model, "it is okay", threshold=0.99)
    assert low.probability_positive == pytest.approx(high.probability_positive)
    assert (low.sentiment, high.sentiment) == ("positive", "negative")


def test_predict_many_keeps_order_and_handles_unknown(model):
    table = predict_many(model, ["best game ever", "!!!", "trash"])
    assert table["sentiment"].tolist() == ["positive", "unknown", "negative"]
    assert table["review"].tolist() == ["best game ever", "!!!", "trash"]
    assert predict_many(model, []).empty


def test_model_info_has_the_metrics_the_app_shows():
    metrics = load_info()["test_metrics"]
    assert {"accuracy", "precision", "recall", "F1"} <= set(metrics)


def test_confident_flag_follows_the_confidence_level(model):
    clear = predict(model, "Crashes every ten minutes. Refunded. Do NOT buy this broken mess.")
    assert clear.sentiment == "negative" and clear.confident is True
    mixed = predict(model, "It's not bad, but it's not good either.")
    assert mixed.confident is False                       # a guess: below the saved level
    assert predict(model, "!!!").confident is None        # not judged at all
    # the level can be overridden: nothing is confident at 100%, everything is at 50%
    assert predict(model, "best game ever", level=1.01).confident is False
    assert predict(model, "It's not bad, but it's not good either.", level=0.5).confident is True


def test_saved_confidence_level_and_results_are_consistent():
    info = load_info()
    assert 0.5 < info["confidence_level"] < 1
    assert info["confident"]["accuracy"] > info["test_metrics"]["accuracy"]
    assert 0 < info["confident"]["reviews_answered"] < 1
    answered = [row["answered"] for row in info["confidence_curve"]]
    assert answered == sorted(answered, reverse=True)     # a higher level never answers more reviews


def test_predict_many_reports_confidence(model):
    table = predict_many(model, ["best game ever", "!!!"])
    assert list(table.columns) == ["review", "sentiment", "probability_positive", "confident"]
    assert table["confident"].tolist()[1] is None


def test_model_input_carries_both_views():
    import text_preprocessing as tp
    doc = tp.model_input("[b]LOVED[/b] it!!! https://x.com")
    assert tp.clean_part(doc) == tp.clean_text("[b]LOVED[/b] it!!! https://x.com")
    assert tp.light_part(doc) == "loved it!!!"
    assert tp.light_part("no separator here") == "" and tp.clean_part("no separator here") == "no separator here"
