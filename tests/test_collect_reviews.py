"""Tests for collect_reviews.py. No network: Steam is replaced by fakes.

Run with:  python -m pytest tests -q
"""

import csv
import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import collect_reviews as cr  # noqa: E402


# ---------------------------------------------------------------- fakes

class FakeResponse:
    def __init__(self, status=200, payload=None):
        self.status_code = status
        self._payload = payload if payload is not None else {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise cr.requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class FakeSession:
    """Returns queued responses in order and records every call."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def get(self, url, params=None, timeout=None):
        self.calls.append((url, dict(params or {})))
        return self.responses.pop(0)


def make_review(rid, voted_up=True, ts=1_700_000_000):
    return {
        "recommendationid": str(rid),
        "author": {"steamid": "76561190000000000", "num_reviews": 3,
                   "playtime_forever": 600, "playtime_at_review": 500,
                   "playtime_last_two_weeks": 10},
        "language": "english", "review": f"review {rid}",
        "timestamp_created": ts, "timestamp_updated": ts,
        "voted_up": voted_up, "votes_up": 2, "votes_funny": 1,
        "weighted_vote_score": 0.5, "comment_count": 0,
        "steam_purchase": True, "received_for_free": False,
        "written_during_early_access": False, "primarily_steam_deck": False,
        "refunded": False,
    }


class FakeFeed:
    """A fake review feed: each window (keyed by start_ts) holds a list of ids."""

    def __init__(self, per_window, page_size=10):
        self.per_window = per_window
        self.page_size = page_size
        self.calls = 0

    def __call__(self, cursor, start_ts, end_ts):
        self.calls += 1
        ids = self.per_window.get(start_ts, [])
        offset = 0 if cursor == "*" else int(cursor)
        page = ids[offset:offset + self.page_size]
        return {"reviews": [make_review(i) for i in page],
                "cursor": str(offset + len(page))}


def windows(n):
    return [cr.Window(f"w{i}", i, i) for i in range(n)]


# ---------------------------------------------------------------- helpers

def test_parse_release_date_formats():
    assert cr.parse_release_date("Dec 9, 2020") == date(2020, 12, 9)
    assert cr.parse_release_date("9 Dec, 2020") == date(2020, 12, 9)
    assert cr.parse_release_date("2020-12-09") == date(2020, 12, 9)
    assert cr.parse_release_date("Coming soon") is None
    assert cr.parse_release_date("") is None


def test_quarter_windows_are_contiguous_and_cover_range():
    ws = cr.quarter_windows(date(2020, 12, 9), date(2022, 2, 15))
    assert [w.label for w in ws] == ["2020-Q4", "2021-Q1", "2021-Q2",
                                     "2021-Q3", "2021-Q4", "2022-Q1"]
    for a, b in zip(ws, ws[1:]):
        assert b.start_ts == a.end_ts + 1          # no gaps, no overlap
    assert cr.to_iso(ws[0].start_ts) == "2020-10-01 00:00:00"


def test_flatten_never_keeps_the_steam_id():
    row = cr.flatten(make_review(42, voted_up=False), 730, "Game")
    assert set(row) == set(cr.REVIEW_COLUMNS)
    assert "76561190000000000" not in [str(v) for v in row.values()]
    assert row["sentiment"] == "negative" and row["voted_up"] is False
    assert row["author_playtime_at_review_min"] == 500
    assert row["created_at"] == "2023-11-14 22:13:20"


def test_flatten_survives_missing_fields():
    row = cr.flatten({"recommendationid": "1"}, 1, "G")
    assert row["review"] == "" and row["author_num_reviews"] == ""


# ---------------------------------------------------------------- sampling

def test_collect_spreads_evenly_across_windows():
    feed = FakeFeed({i: list(range(i * 1000, i * 1000 + 50)) for i in range(4)})
    got, per_window = cr.collect_balanced(feed, windows(4), 40, set())
    assert len(got) == 40
    assert per_window == {"w0": 10, "w1": 10, "w2": 10, "w3": 10}


def test_collect_redistributes_when_a_window_is_thin():
    feed = FakeFeed({0: [1, 2], 1: list(range(100, 200)), 2: list(range(200, 300))})
    got, per_window = cr.collect_balanced(feed, windows(3), 30, set())
    assert len(got) == 30
    assert per_window["w0"] == 2
    assert per_window["w1"] + per_window["w2"] == 28
    assert abs(per_window["w1"] - per_window["w2"]) <= 2


def test_collect_stops_when_everything_runs_out():
    feed = FakeFeed({0: [1, 2, 3], 1: [4]})
    got, _ = cr.collect_balanced(feed, windows(3), 100, set())
    assert sorted(int(r["recommendationid"]) for r in got) == [1, 2, 3, 4]


def test_collect_skips_ids_already_seen():
    seen = {"1", "2"}
    feed = FakeFeed({0: [1, 2, 3, 4]})
    got, _ = cr.collect_balanced(feed, windows(1), 10, seen)
    assert [r["recommendationid"] for r in got] == ["3", "4"]
    assert seen == {"1", "2", "3", "4"}


def test_collect_does_not_loop_forever_on_a_repeating_cursor():
    calls = []

    def stuck_feed(cursor, start_ts, end_ts):
        calls.append(cursor)
        return {"reviews": [make_review(len(calls))], "cursor": "same"}

    got, _ = cr.collect_balanced(stuck_feed, windows(1), 50, set())
    assert len(calls) == 2 and len(got) == 2


def test_collect_treats_a_failed_fetch_as_an_empty_window():
    got, _ = cr.collect_balanced(lambda c, s, e: None, windows(2), 5, set())
    assert got == []


# ---------------------------------------------------------------- client

def test_client_retries_after_rate_limit():
    session = FakeSession([FakeResponse(429),
                           FakeResponse(200, {"response": {"reviews": [make_review(1)]}})])
    waits = []
    client = cr.SteamClient(session=session, sleep=waits.append, pause=0)
    data = client.fetch_reviews(730, 1)
    assert len(data["reviews"]) == 1
    assert client.retries == 1 and client.failed_requests == 0
    assert waits[0] == 30


def test_client_gives_up_after_max_retries():
    session = FakeSession([FakeResponse(500)] * 3)
    client = cr.SteamClient(session=session, sleep=lambda s: None, pause=0, max_retries=3)
    assert client.fetch_reviews(730, 1) is None
    assert client.failed_requests == 1 and client.requests_made == 3


def test_client_sends_sentiment_language_and_date_range():
    session = FakeSession([FakeResponse(200, {"response": {}})])
    client = cr.SteamClient(session=session, sleep=lambda s: None, language="german")
    client.fetch_reviews(730, 2, "abc", 100, 200)
    params = session.calls[0][1]
    assert params["review_type"] == 2 and params["languages[0]"] == "german"
    assert params["cursor"] == "abc"
    assert (params["date_range_start"], params["date_range_end"]) == (100, 200)


# ---------------------------------------------------------------- end to end

class FakeClient:
    """Stands in for SteamClient in run(): no network at all."""
    language = "english"
    requests_made = retries = failed_requests = 0

    def __init__(self, positives=500, negatives=500):
        self.n = {1: positives, 2: negatives}

    def fetch_game_info(self, app_id, fallback_name=""):
        row = {c: "" for c in cr.GAME_COLUMNS}
        row.update(app_id=app_id, game=fallback_name or "Fake Game",
                   release_date="2024-01-15", genres="RPG")
        return row

    def fetch_reviews(self, app_id, review_type, cursor="*", start_ts=None, end_ts=None,
                      page_size=100):
        # Every quarter holds n/4 reviews with ids unique to app/type/quarter.
        per_quarter = self.n[review_type] // 4
        offset = 0 if cursor == "*" else int(cursor)
        base = f"{app_id}-{review_type}-{start_ts}-"
        page = [make_review(base + str(i), voted_up=review_type == 1, ts=start_ts + i)
                for i in range(offset, min(offset + 20, per_quarter))]
        return {"reviews": page, "cursor": str(offset + len(page))}


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def test_run_writes_balanced_files_and_report(tmp_path):
    report = cr.run(FakeClient(), {1: "A", 2: "B"}, 40, tmp_path, today=date(2024, 12, 1))
    rows = read_rows(tmp_path / "steam_reviews_raw.csv")
    assert len(rows) == 160
    assert report["summary"]["duplicate_ids"] == 0
    assert report["summary"]["by_game_and_sentiment"] == {
        "A | negative": 40, "A | positive": 40, "B | negative": 40, "B | positive": 40}
    assert report["shortfalls"] == []
    assert len(read_rows(tmp_path / "steam_games.csv")) == 2
    assert (tmp_path / "collection_report.json").exists()
    # spread over all four quarters of 2024
    assert set(report["reviews_per_quarter_this_run"]["A | positive"].values()) == {10}


def test_run_reports_a_shortfall(tmp_path):
    report = cr.run(FakeClient(negatives=8), {1: "A"}, 40, tmp_path, today=date(2024, 12, 1))
    assert report["shortfalls"] == [
        {"game": "A", "sentiment": "negative", "wanted": 40, "got": 8}]


def test_run_resumes_without_duplicates(tmp_path):
    cr.run(FakeClient(), {1: "A"}, 20, tmp_path, today=date(2024, 12, 1))
    report = cr.run(FakeClient(), {1: "A", 2: "B"}, 40, tmp_path, today=date(2024, 12, 1))
    rows = read_rows(tmp_path / "steam_reviews_raw.csv")
    assert report["resumed"] is True
    assert len(rows) == 160
    assert len({r["review_id"] for r in rows}) == 160


def test_fresh_replaces_the_old_file(tmp_path):
    cr.run(FakeClient(), {1: "A"}, 20, tmp_path, today=date(2024, 12, 1))
    cr.run(FakeClient(), {1: "A"}, 8, tmp_path, fresh=True, today=date(2024, 12, 1))
    assert len(read_rows(tmp_path / "steam_reviews_raw.csv")) == 16


def test_resume_refuses_a_file_with_other_columns(tmp_path):
    (tmp_path / "steam_reviews_raw.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="--fresh"):
        cr.run(FakeClient(), {1: "A"}, 4, tmp_path, today=date(2024, 12, 1))
