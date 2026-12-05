"""Tests for the dashboard data helpers (small hand-made data, no network)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import dashboard_data as dd  # noqa: E402
from sentiment_predictor import MODEL_PATH, load_model  # noqa: E402


@pytest.fixture
def reviews():
    return pd.DataFrame({
        "game_short": ["CS2", "CS2", "CS2", "PUBG", "PUBG", "PUBG"],
        "sentiment": ["positive", "negative", "negative", "positive", "positive", "negative"],
        "review_year": [2020, 2020, 2021, 2021, 2022, 2022],
        "n_words": [1, 40, 3, 2, 200, 12],
        "playtime_at_review_h": [5.0, 100.0, 10.0, 300.0, 50.0, 2.0],
        "playtime_bin": ["low", "high", "low", "very high", "medium", "low"],
        "clean_text": ["good", "not good game crash", "bad", "good fun", "good game love", "crash crash"],
        "review": ["Good", "Not good, game crashes", "bad", "good fun", "Good game, love it", "crash crash"],
        "created_at": pd.to_datetime(["2020-01-01"] * 6),
    })


def test_filter_by_game_year_and_sentiment(reviews):
    assert len(dd.filter_reviews(reviews)) == 6
    assert len(dd.filter_reviews(reviews, games=["CS2"])) == 3
    assert len(dd.filter_reviews(reviews, years=(2021, 2022))) == 4
    assert len(dd.filter_reviews(reviews, sentiment="negative")) == 3
    assert len(dd.filter_reviews(reviews, games=["PUBG"], years=(2022, 2022), sentiment="positive")) == 1
    assert dd.filter_reviews(reviews, games=[]).empty


def test_kpis(reviews):
    k = dd.kpis(reviews)
    assert k["reviews"] == 6 and k["games"] == 2
    assert k["positive_share"] == pytest.approx(0.5)
    assert k["median_words"] == pytest.approx(7.5)
    empty = dd.kpis(reviews.iloc[0:0])
    assert empty["reviews"] == 0 and empty["positive_share"] is None


def test_sentiment_by_game_shares_sum_to_one(reviews):
    table = dd.sentiment_by_game(reviews)
    assert table.groupby("game_short")["share"].sum().tolist() == pytest.approx([1.0, 1.0])
    cs2_neg = table[(table.game_short == "CS2") & (table.sentiment == "negative")].iloc[0]
    assert cs2_neg["reviews"] == 2 and cs2_neg["share"] == pytest.approx(2 / 3)


def test_positive_share_by_year_drops_thin_years(reviews):
    assert dd.positive_share_by_year(reviews, min_reviews=30).empty
    table = dd.positive_share_by_year(reviews, min_reviews=1)
    row = table[(table.game_short == "CS2") & (table.review_year == 2020)].iloc[0]
    assert row["positive_share"] == pytest.approx(0.5) and row["reviews"] == 2


def test_length_buckets(reviews):
    table = dd.length_buckets(reviews)
    assert set(table["length"]) == set(dd.LENGTH_LABELS)
    assert table.groupby("sentiment")["share"].sum().tolist() == pytest.approx([1.0, 1.0])
    one_word_pos = table[(table.length == "1 word") & (table.sentiment == "positive")].iloc[0]
    assert one_word_pos["reviews"] == 1
    assert table[(table.length == "100+") & (table.sentiment == "positive")].iloc[0]["reviews"] == 1


def test_negative_share_by_playtime_is_ordered(reviews):
    table = dd.negative_share_by_playtime(reviews)
    assert table["playtime_bin"].tolist() == ["low", "medium", "high", "very high"]
    assert table.iloc[0]["negative_share"] == pytest.approx(2 / 3)


def test_top_terms_counts_reviews_not_repeats(reviews):
    table = dd.top_terms(reviews, n=3)
    neg = table[table.sentiment == "negative"].set_index("term")
    assert neg.loc["crash", "reviews"] == 2          # "crash crash" counts once
    assert "game" not in set(table["term"])          # skipped as uninformative
    pos = table[table.sentiment == "positive"]
    assert pos.iloc[0]["term"] == "good" and pos.iloc[0]["share"] == pytest.approx(1.0)


# ------------------------------------------------------------------ live reviews

class FakeClient:
    def __init__(self, pages):
        self.pages, self.calls = pages, []

    def fetch_reviews(self, app_id, review_type, cursor="*", page_size=100, **_):
        self.calls.append((app_id, review_type, cursor, page_size))
        return self.pages.get(cursor)


def raw(i, text, up):
    return {"recommendationid": str(i), "review": text, "voted_up": up, "timestamp_created": 1700000000 + i,
            "author": {}}


def test_fetch_latest_reviews_pages_and_removes_duplicates():
    client = FakeClient({
        "*": {"reviews": [raw(1, "great", True), raw(2, "bad", False)], "cursor": "A"},
        "A": {"reviews": [raw(2, "bad", False), raw(3, "fun", True)], "cursor": "B"},
        "B": {"reviews": [], "cursor": "B"},
    })
    rows = dd.fetch_latest_reviews(client, 730, "Counter-Strike 2", limit=10)
    assert [r["review_id"] for r in rows] == ["1", "2", "3"]
    assert client.calls[0][:3] == (730, 0, "*")
    assert rows[0]["sentiment"] == "positive" and rows[1]["sentiment"] == "negative"


def test_fetch_latest_reviews_respects_limit_and_failed_requests():
    client = FakeClient({"*": {"reviews": [raw(i, "x", True) for i in range(5)], "cursor": "A"}})
    assert len(dd.fetch_latest_reviews(client, 1, "g", limit=3)) == 3
    assert client.calls[0][3] == 3
    assert dd.fetch_latest_reviews(FakeClient({}), 1, "g", limit=3) == []


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained yet")
def test_score_and_summarise_live_reviews():
    rows = [{"created_at": "2026-01-01", "review": "best game ever", "sentiment": "positive"},
            {"created_at": "2026-01-01", "review": "boring waste of money", "sentiment": "negative"},
            {"created_at": "2026-01-01", "review": "best game ever", "sentiment": "negative"},
            {"created_at": "2026-01-01", "review": "!!!", "sentiment": "positive"}]
    scored = dd.score_live_reviews(load_model(), rows)
    assert scored["predicted"].tolist() == ["positive", "negative", "positive", "unknown"]
    assert scored["correct"].tolist()[:3] == [True, True, False]
    summary = dd.live_summary(scored)
    assert summary["fetched"] == 4 and summary["judged"] == 3 and summary["unknown"] == 1
    assert summary["accuracy"] == pytest.approx(2 / 3)
    assert summary["predicted_positive_share"] == pytest.approx(2 / 3)
    assert summary["actual_positive_share"] == pytest.approx(0.5)
    assert summary["confident"] == int(scored["confident"].fillna(False).sum()) >= 1
    assert 0 <= summary["confident_accuracy"] <= 1


def test_real_cleaned_data_loads_if_present():
    if not dd.CLEAN_PATH.exists():
        pytest.skip("cleaned data not built yet")
    df = dd.load_reviews()
    assert len(df) > 30000 and df["clean_text"].notna().all()
    assert set(df["sentiment"]) == {"positive", "negative"}


def test_search_reviews_filters_and_searches(reviews):
    total, rows = dd.search_reviews(reviews)
    assert total == 6 and len(rows) == 6
    total, rows = dd.search_reviews(reviews, query="GOOD")
    assert total == 4                                   # case-insensitive, on the original text
    total, rows = dd.search_reviews(reviews, query="good game")
    assert total == 2                                   # every word must be present
    total, _ = dd.search_reviews(reviews, query="good", sentiment="negative")
    assert total == 1
    total, _ = dd.search_reviews(reviews, games=["PUBG"], years=(2022, 2022))
    assert total == 2
    total, _ = dd.search_reviews(reviews, min_words=10, max_words=50)
    assert total == 2
    assert dd.search_reviews(reviews, query="zzz")[0] == 0


def test_search_reviews_sorts_and_pages(reviews):
    total, rows = dd.search_reviews(reviews, sort="longest", page=1, page_size=2)
    assert total == 6 and rows["n_words"].tolist() == [200, 40]
    _, rows = dd.search_reviews(reviews, sort="longest", page=3, page_size=2)
    assert rows["n_words"].tolist() == [2, 1]
    _, rows = dd.search_reviews(reviews, sort="shortest", page=9, page_size=2)
    assert rows.empty
    _, rows = dd.search_reviews(reviews, sort="nonsense", page=0, page_size=1000)
    assert len(rows) == 6                               # bad values fall back safely


def test_median_words_by_game_and_reviews_by_year(reviews):
    table = dd.median_words_by_game(reviews).set_index(["game_short", "sentiment"])["median_words"]
    assert table[("CS2", "negative")] == pytest.approx(21.5)
    years = dd.reviews_by_year(reviews)
    assert years["reviews"].sum() == 6


def test_reviews_csv_has_every_match_not_one_page(reviews):
    import csv, io
    full = reviews.assign(review_id=range(6), game=reviews["game_short"])
    rows = list(csv.DictReader(io.StringIO(dd.reviews_csv(full, query="good", sort="longest"))))
    assert [r["n_words"] for r in rows] == ["200", "40", "2", "1"]
    assert list(rows[0]) == dd.EXPORT_COLUMNS and rows[0]["created_at"] == "2020-01-01"
