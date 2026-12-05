"""
Steam review collector for the IDS sentiment-analysis project.

What it produces (all under data/raw/ by default):
    steam_reviews_raw.csv     one row per review, untouched text + features
    steam_games.csv           one row per game: genre, price, release date, scores
    collection_report.json    what was collected, when, and any shortfalls

How it samples:
    * Balanced: the same number of positive and negative reviews per game.
    * Spread over time: each game's history is cut into quarters (3-month
      windows) from its release date until today, and reviews are taken
      evenly from every quarter. If a quarter has too few reviews, the
      shortfall is shared out among the other quarters.
    * No cleaning. Junk and one-word reviews stay in on purpose, because
      removing them is part of the preprocessing step of the project.

Other behaviour:
    * Resume: re-running continues an unfinished file instead of starting over.
      Use --fresh to start from scratch.
    * The reviewer's Steam ID is never saved.

Usage:
    python collect_reviews.py                      # 3000 positive + 3000 negative per game
    python collect_reviews.py --per-class 200      # smaller run
    python collect_reviews.py --games 730 1245620  # choose games by Steam app id
    python collect_reviews.py --fresh              # ignore any existing file
"""

import argparse
import csv
import json
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import requests

REVIEWS_URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
APP_DETAILS_URL = "https://store.steampowered.com/api/appdetails"

# appid -> name. Different genres, with two "Mixed" games (Starfield, PUBG)
# so the negative reviews do not all come from one kind of game.
DEFAULT_GAMES = {
    730: "Counter-Strike 2",
    1091500: "Cyberpunk 2077",
    1716740: "Starfield",
    1245620: "ELDEN RING",
    578080: "PUBG: BATTLEGROUNDS",
    275850: "No Man's Sky",
}

REVIEW_TYPES = {"positive": 1, "negative": 2}
PAGE_SIZE = 100                        # the feed's maximum
FALLBACK_START = date(2013, 10, 1)     # used when a release date can't be read

REVIEW_COLUMNS = [
    "review_id", "app_id", "game", "review", "voted_up", "sentiment",
    "language", "created_at", "updated_at",
    "votes_up", "votes_funny", "weighted_vote_score", "comment_count",
    "steam_purchase", "received_for_free", "written_during_early_access",
    "primarily_steam_deck", "refunded", "has_developer_response",
    "author_num_reviews", "author_playtime_forever_min",
    "author_playtime_at_review_min", "author_playtime_last_two_weeks_min",
]

GAME_COLUMNS = [
    "app_id", "game", "release_date", "developers", "publishers", "genres",
    "categories", "is_free", "price_usd", "metacritic_score",
    "windows", "mac", "linux",
    "review_score_desc", "total_positive", "total_negative", "total_reviews",
]


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def to_iso(ts):
    """Unix timestamp -> 'YYYY-MM-DD HH:MM:SS' in UTC ('' if missing)."""
    if not ts:
        return ""
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def parse_release_date(text):
    """Parse Steam's release date text, e.g. 'Dec 9, 2020'. None if unreadable."""
    for fmt in ("%Y-%m-%d", "%b %d, %Y", "%d %b, %Y", "%B %d, %Y", "%d %B, %Y", "%b %Y", "%Y"):
        try:
            return datetime.strptime(text.strip(), fmt).date()
        except (ValueError, AttributeError):
            continue
    return None


@dataclass
class Window:
    """One slice of time to pull reviews from, plus where we are in it."""
    label: str                 # e.g. '2021-Q3'
    start_ts: int
    end_ts: int
    cursor: str = "*"
    exhausted: bool = False    # True when the feed has nothing more for it
    buffer: list = field(default_factory=list)   # fetched but not yet used
    seen_cursors: set = field(default_factory=set)

    @property
    def done(self):
        return self.exhausted and not self.buffer


def quarter_windows(start, end):
    """Cut the period from `start` (date) to `end` (date) into calendar quarters."""
    windows = []
    year, quarter = start.year, (start.month - 1) // 3 + 1
    while date(year, 3 * quarter - 2, 1) <= end:
        q_start = datetime(year, 3 * quarter - 2, 1, tzinfo=timezone.utc)
        nxt_year, nxt_quarter = (year + 1, 1) if quarter == 4 else (year, quarter + 1)
        q_end = datetime(nxt_year, 3 * nxt_quarter - 2, 1, tzinfo=timezone.utc)
        windows.append(Window(f"{year}-Q{quarter}", int(q_start.timestamp()),
                              int(q_end.timestamp()) - 1))
        year, quarter = nxt_year, nxt_quarter
    return windows


def flatten(review, app_id, game):
    """Turn one review from the feed into a flat CSV row.

    The reviewer's Steam ID is deliberately left out: we don't need it and
    it identifies a person.
    """
    author = review.get("author", {})
    voted_up = bool(review.get("voted_up"))
    return {
        "review_id": str(review.get("recommendationid")),
        "app_id": app_id,
        "game": game,
        "review": review.get("review", ""),
        "voted_up": voted_up,
        "sentiment": "positive" if voted_up else "negative",
        "language": review.get("language", ""),
        "created_at": to_iso(review.get("timestamp_created")),
        "updated_at": to_iso(review.get("timestamp_updated")),
        "votes_up": review.get("votes_up", 0),
        "votes_funny": review.get("votes_funny", 0),
        "weighted_vote_score": review.get("weighted_vote_score", 0),
        "comment_count": review.get("comment_count", 0),
        "steam_purchase": review.get("steam_purchase", ""),
        "received_for_free": review.get("received_for_free", ""),
        "written_during_early_access": review.get("written_during_early_access", ""),
        "primarily_steam_deck": review.get("primarily_steam_deck", ""),
        "refunded": review.get("refunded", ""),
        "has_developer_response": bool(review.get("developer_response")),
        "author_num_reviews": author.get("num_reviews", ""),
        "author_playtime_forever_min": author.get("playtime_forever", ""),
        "author_playtime_at_review_min": author.get("playtime_at_review", ""),
        "author_playtime_last_two_weeks_min": author.get("playtime_last_two_weeks", ""),
    }


# --------------------------------------------------------------------------
# Talking to Steam
# --------------------------------------------------------------------------

class SteamClient:
    """Thin wrapper around the two public Steam feeds, with retries."""

    def __init__(self, session=None, pause=0.7, max_retries=5, sleep=time.sleep,
                 language="english"):
        self.session = session or requests.Session()
        if session is None:
            self.session.headers["User-Agent"] = "ids-course-project-review-collector/2.0"
        self.pause = pause
        self.max_retries = max_retries
        self.sleep = sleep
        self.language = language
        self.requests_made = 0
        self.retries = 0
        self.failed_requests = 0

    def _get_json(self, url, params):
        """GET with retries. Returns parsed JSON, or None after repeated failure."""
        for attempt in range(1, self.max_retries + 1):
            self.requests_made += 1
            try:
                resp = self.session.get(url, params=params, timeout=30)
                if resp.status_code == 429:
                    self.retries += 1
                    wait = 30 * attempt
                    print(f"    rate limited, waiting {wait}s")
                    self.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp.json()
            except (requests.RequestException, ValueError) as err:
                self.retries += 1
                wait = 5 * attempt
                print(f"    request failed ({err}), retry {attempt}/{self.max_retries} in {wait}s")
                self.sleep(wait)
        self.failed_requests += 1
        return None

    def fetch_reviews(self, app_id, review_type, cursor="*", start_ts=None, end_ts=None,
                      page_size=PAGE_SIZE):
        """One page of reviews (newest first inside the date range)."""
        params = {
            "appid": app_id,
            "filter": 1,                  # Recent: paging ends cleanly with this sort
            "review_type": review_type,   # 1 = positive only, 2 = negative only
            "purchase_type": 1,           # all purchase sources
            "languages[0]": self.language,
            "num_per_page": page_size,
            "cursor": cursor,
        }
        if start_ts is not None and end_ts is not None:
            params["date_range_start"] = start_ts
            params["date_range_end"] = end_ts
        data = self._get_json(REVIEWS_URL, params)
        self.sleep(self.pause)
        return None if data is None else data.get("response", {})

    def fetch_game_info(self, app_id, fallback_name=""):
        """Details for one game as a flat row for steam_games.csv."""
        row = {col: "" for col in GAME_COLUMNS}
        row.update(app_id=app_id, game=fallback_name)

        details = self._get_json(APP_DETAILS_URL, {"appids": app_id, "cc": "us", "l": "english"})
        self.sleep(self.pause)
        entry = (details or {}).get(str(app_id), {})
        if entry.get("success"):
            d = entry["data"]
            released = parse_release_date(d.get("release_date", {}).get("date", ""))
            price = d.get("price_overview") or {}
            platforms = d.get("platforms", {})
            row.update(
                game=d.get("name", fallback_name),
                release_date=released.isoformat() if released else "",
                developers="; ".join(d.get("developers", [])),
                publishers="; ".join(d.get("publishers", [])),
                genres="; ".join(g["description"] for g in d.get("genres", [])),
                categories="; ".join(c["description"] for c in d.get("categories", [])),
                is_free=d.get("is_free", ""),
                price_usd=price["initial"] / 100 if "initial" in price else (0 if d.get("is_free") else ""),
                metacritic_score=(d.get("metacritic") or {}).get("score", ""),
                windows=platforms.get("windows", ""),
                mac=platforms.get("mac", ""),
                linux=platforms.get("linux", ""),
            )

        # Overall review totals come from the first page of the review feed.
        summary = (self.fetch_reviews(app_id, 0, page_size=1) or {}).get("query_summary", {})
        row.update(
            review_score_desc=summary.get("review_score_desc", ""),
            total_positive=summary.get("total_positive", ""),
            total_negative=summary.get("total_negative", ""),
            total_reviews=summary.get("total_reviews", ""),
        )
        return row


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------

def _pull(fetch, window, want, seen_ids):
    """Take up to `want` new reviews from one window, fetching pages as needed."""
    taken = []
    while len(taken) < want:
        while window.buffer and len(taken) < want:
            review = window.buffer.pop(0)
            rid = str(review.get("recommendationid"))
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            taken.append(review)
        if len(taken) >= want or window.exhausted:
            break
        data = fetch(window.cursor, window.start_ts, window.end_ts)
        reviews = (data or {}).get("reviews", [])
        if not reviews:
            window.exhausted = True
            break
        window.buffer.extend(reviews)
        cursor = data.get("cursor")
        if not cursor or cursor in window.seen_cursors:
            window.exhausted = True
        else:
            window.seen_cursors.add(cursor)
            window.cursor = cursor
    return taken


def collect_balanced(fetch, windows, target, seen_ids):
    """Collect `target` reviews spread as evenly as possible over `windows`.

    `fetch(cursor, start_ts, end_ts)` returns one page of the feed.
    Works in rounds: each round shares what is still needed equally among
    the windows that still have reviews, so thin windows hand their
    shortfall to fuller ones. Returns (reviews, {window label: count}).
    """
    collected = []
    per_window = Counter()
    while len(collected) < target:
        active = [w for w in windows if not w.done]
        if not active:
            break
        quota = max(1, math.ceil((target - len(collected)) / len(active)))
        for window in active:
            want = min(quota, target - len(collected))
            if want <= 0:
                break
            got = _pull(fetch, window, want, seen_ids)
            collected.extend(got)
            per_window[window.label] += len(got)
    return collected, dict(per_window)


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------

def load_existing(path):
    """Read an unfinished output file. Returns (seen ids, {(app_id, sentiment): count})."""
    seen, counts = set(), Counter()
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != REVIEW_COLUMNS:
            raise ValueError(
                f"{path} has different columns from this version of the script. "
                "Run again with --fresh to replace it."
            )
        for row in reader:
            seen.add(row["review_id"])
            counts[(int(row["app_id"]), row["sentiment"])] += 1
    return seen, counts


def summarize(path):
    """Read the finished CSV back and return basic quality checks."""
    by_game, by_year = Counter(), Counter()
    ids, empty, short = [], 0, 0
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        csv.field_size_limit(10**9)      # a few reviews are longer than the default limit
        for row in csv.DictReader(f):
            ids.append(row["review_id"])
            by_game[(row["game"], row["sentiment"])] += 1
            by_year[row["created_at"][:4]] += 1
            words = len(row["review"].split())
            empty += words == 0
            short += 0 < words <= 3
    return {
        "total_reviews": len(ids),
        "duplicate_ids": len(ids) - len(set(ids)),
        "empty_reviews": empty,
        "reviews_of_1_to_3_words": short,
        "by_game_and_sentiment": {f"{g} | {s}": n for (g, s), n in sorted(by_game.items())},
        "by_year": dict(sorted(by_year.items())),
    }


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def run(client, games, per_class, out_dir, fresh=False, today=None):
    """Collect everything and write the three output files. Returns the report."""
    today = today or datetime.now(timezone.utc).date()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reviews_path = out_dir / "steam_reviews_raw.csv"
    games_path = out_dir / "steam_games.csv"
    report_path = out_dir / "collection_report.json"
    started = time.time()

    seen_ids, existing = set(), Counter()
    resuming = reviews_path.exists() and not fresh
    if resuming:
        seen_ids, existing = load_existing(reviews_path)
        print(f"Resuming: {len(seen_ids)} reviews already in {reviews_path}")

    game_rows, shortfalls, spread = [], [], {}
    with reviews_path.open("a" if resuming else "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=REVIEW_COLUMNS)
        if not resuming:
            writer.writeheader()

        for app_id, fallback_name in games.items():
            info = client.fetch_game_info(app_id, fallback_name)
            game_rows.append(info)
            game = info["game"] or f"app {app_id}"
            released = parse_release_date(info["release_date"]) or FALLBACK_START
            print(f"{game} ({app_id}), released {released}")

            for label, review_type in REVIEW_TYPES.items():
                already = existing[(app_id, label)]
                need = per_class - already
                if need <= 0:
                    print(f"  {label}: already complete ({already})")
                    continue
                windows = quarter_windows(max(released, FALLBACK_START), today)

                def fetch(cursor, start_ts, end_ts, _id=app_id, _type=review_type):
                    return client.fetch_reviews(_id, _type, cursor, start_ts, end_ts)

                reviews, per_window = collect_balanced(fetch, windows, need, seen_ids)
                writer.writerows(flatten(r, app_id, game) for r in reviews)
                f.flush()
                spread[f"{game} | {label}"] = per_window
                got = already + len(reviews)
                note = ""
                if got < per_class:
                    note = "  <- fewer than requested"
                    shortfalls.append({"game": game, "sentiment": label,
                                       "wanted": per_class, "got": got})
                print(f"  {label}: {got} across {len(per_window)} quarters{note}")

    with games_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=GAME_COLUMNS)
        writer.writeheader()
        writer.writerows(game_rows)

    report = {
        "collected_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
        "language": client.language,
        "per_class_target": per_class,
        "resumed": resuming,
        "minutes_taken": round((time.time() - started) / 60, 1),
        "requests_made": client.requests_made,
        "retries": client.retries,
        "failed_requests": client.failed_requests,
        "shortfalls": shortfalls,
        "summary": summarize(reviews_path),
        "reviews_per_quarter_this_run": spread,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description="Collect Steam reviews into CSV files.")
    parser.add_argument("--per-class", type=int, default=3000,
                        help="reviews per sentiment per game (default 3000)")
    parser.add_argument("--games", type=int, nargs="+", metavar="APPID",
                        help="Steam app ids to collect (default: the built-in six)")
    parser.add_argument("--language", default="english", help="review language (default english)")
    parser.add_argument("--out-dir", default="data/raw", help="output folder (default data/raw)")
    parser.add_argument("--fresh", action="store_true",
                        help="start over instead of resuming an existing file")
    args = parser.parse_args()

    games = {a: DEFAULT_GAMES.get(a, "") for a in args.games} if args.games else DEFAULT_GAMES
    client = SteamClient(language=args.language)
    report = run(client, games, args.per_class, args.out_dir, fresh=args.fresh)

    s = report["summary"]
    print(f"\nSaved {s['total_reviews']} reviews to {Path(args.out_dir) / 'steam_reviews_raw.csv'}")
    print(f"Duplicates: {s['duplicate_ids']} | empty: {s['empty_reviews']} "
          f"| 1-3 words: {s['reviews_of_1_to_3_words']}")
    print("By year: " + ", ".join(f"{y}: {n}" for y, n in s["by_year"].items()))
    print(f"Requests: {report['requests_made']} | failed: {report['failed_requests']} "
          f"| time: {report['minutes_taken']} min")
    if report["shortfalls"]:
        print("Shortfalls:", report["shortfalls"])


if __name__ == "__main__":
    main()
