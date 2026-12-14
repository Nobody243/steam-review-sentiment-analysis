"""Tests for the web API (real model and data, Steam replaced by a fake)."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import api  # noqa: E402
import dashboard_data as dd  # noqa: E402
from sentiment_predictor import MODEL_PATH  # noqa: E402

pytestmark = pytest.mark.skipif(not (MODEL_PATH.exists() and dd.CLEAN_PATH.exists()),
                                reason="model or cleaned data not built yet")
client = TestClient(api.app)


def test_meta():
    body = client.get("/api/meta").json()
    assert len(body["games"]) == 6 and body["total_reviews"] > 30000
    assert body["years"][0] < body["years"][1]
    assert "accuracy" in body["model"]["test_metrics"]


def test_overview_all_and_filtered():
    everything = client.get("/api/overview").json()
    assert everything["kpis"]["reviews"] > 30000
    assert 0.45 < everything["kpis"]["positive_share"] < 0.55
    assert len(everything["steam_ratings"]) == 6 and len(everything["top_terms"]) == 20
    one = client.get("/api/overview", params={"games": "CS2", "sentiment": "negative"}).json()
    assert one["kpis"]["positive_share"] == 0 and one["kpis"]["games"] == 1
    assert len(one["steam_ratings"]) == 1
    assert one["kpis"]["reviews"] < everything["kpis"]["reviews"]


def test_overview_with_no_matching_reviews_is_empty_not_an_error():
    body = client.get("/api/overview", params={"games": "NoSuchGame"}).json()
    assert body["kpis"]["reviews"] == 0 and body["top_terms"] == []


def test_reviews_search_and_paging():
    first = client.get("/api/reviews", params={"q": "refund", "sentiment": "negative", "page_size": 10}).json()
    assert first["total"] > 10 and len(first["rows"]) == 10
    assert all("refund" in r["review"].lower() and r["sentiment"] == "negative" for r in first["rows"])
    second = client.get("/api/reviews", params={"q": "refund", "sentiment": "negative", "page_size": 10,
                                                "page": 2}).json()
    assert {r["review_id"] for r in first["rows"]}.isdisjoint(r["review_id"] for r in second["rows"])
    longest = client.get("/api/reviews", params={"sort": "longest", "page_size": 3}).json()["rows"]
    assert longest[0]["n_words"] >= longest[1]["n_words"] >= longest[2]["n_words"]
    assert client.get("/api/reviews", params={"q": "qqqzzzxxx"}).json()["total"] == 0
    assert client.get("/api/reviews", params={"page_size": 1000}).status_code == 422


def test_predict():
    good = client.post("/api/predict", json={"review": "best game ever"}).json()
    assert good["sentiment"] == "positive" and good["probability_positive"] > 0.5
    assert good["contributions"] and {"term", "contribution"} <= set(good["contributions"][0])
    bad = client.post("/api/predict", json={"review": "not worth the money"}).json()
    assert bad["sentiment"] == "negative"
    unknown = client.post("/api/predict", json={"review": "!!!"}).json()
    assert unknown["sentiment"] == "unknown" and unknown["probability_positive"] is None
    assert unknown["contributions"] == []


def test_preprocess_shows_every_step():
    review = "[h1]SOOOO good[/h1] but it DOESN'T work!! Crashes every 5 minutes, 3/10 http://x.com"
    body = client.post("/api/preprocess", json={"review": review}).json()
    steps = {s["id"]: s for s in body["steps"]}
    assert list(steps) == ["raw", "markup", "lower", "contractions", "numerals", "letters", "stopwords", "lemmatise"]
    assert steps["letters"]["text"] == "soo good but it does not work crashes every minutes scorelow"
    assert steps["lemmatise"]["text"] == "soo good not work crash every minute scorelow"
    assert steps["stopwords"]["removed"] == ["but", "it", "does"]
    assert body["prediction"]["cleaned"] == steps["lemmatise"]["text"]
    assert body["prediction"]["sentiment"] == "negative"


def test_predict_batch_skips_blank_lines():
    body = client.post("/api/predict-batch", json={"reviews": ["good game", "  ", "trash", "!!!"]}).json()
    assert [r["sentiment"] for r in body["rows"]] == ["positive", "negative", "unknown"]
    assert {k: body["counts"][k] for k in ("positive", "negative", "unknown")} == {"positive": 1, "negative": 1, "unknown": 1}
    assert body["counts"]["confident"] == 2 and body["truncated"] is False


def test_live_uses_steam_and_scores(monkeypatch):
    calls = []

    def fake_fetch(_client, app_id, game, limit):
        calls.append((app_id, limit))
        return [{"review_id": "1", "created_at": "2026-01-01 00:00:00", "review": "best game ever", "sentiment": "positive"},
                {"review_id": "2", "created_at": "2026-01-02 00:00:00", "review": "boring trash", "sentiment": "negative"}]

    monkeypatch.setattr(dd, "fetch_latest_reviews", fake_fetch)
    api.get("live_cache").clear()
    body = client.get("/api/live", params={"app_id": 730, "limit": 50}).json()
    assert body["game"] == "Counter-Strike 2" and body["summary"]["accuracy"] == 1.0
    assert len(body["rows"]) == 2
    client.get("/api/live", params={"app_id": 730, "limit": 50})
    assert calls == [(730, 50)]                       # second call served from the cache
    assert client.get("/api/live", params={"app_id": 1, "limit": 50}).status_code == 404


def test_live_reports_a_steam_failure(monkeypatch):
    monkeypatch.setattr(dd, "fetch_latest_reviews", lambda *a: [])
    api.get("live_cache").clear()
    assert client.get("/api/live", params={"app_id": 730, "limit": 60}).status_code == 502


def test_model_details():
    body = client.get("/api/model").json()
    assert len(body["top_positive"]) == 12 and body["top_positive"][0]["weight"] > 0
    assert body["top_negative"][0]["weight"] < 0
    cm = body["evaluation"]["confusion_matrix"]
    assert cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"] == body["evaluation"]["test_reviews"]
    assert sum(m["selected"] for m in body["evaluation"]["models"]) == 1


def test_reviews_csv_download_matches_the_search():
    params = {"q": "refund", "sentiment": "negative"}
    total = client.get("/api/reviews", params=params).json()["total"]
    response = client.get("/api/reviews.csv", params=params)
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/csv")
    assert "attachment" in response.headers["content-disposition"]
    import csv, io
    rows = list(csv.DictReader(io.StringIO(response.text.lstrip("\ufeff"))))
    assert len(rows) == total > 0
    assert set(rows[0]) >= {"review_id", "game", "sentiment", "review", "clean_text", "n_words"}
    assert all(r["sentiment"] == "negative" and "refund" in r["review"].lower() for r in rows)
