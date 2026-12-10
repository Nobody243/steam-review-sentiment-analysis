"""Data helpers for the dashboard pages of the app.

Everything here is plain pandas with no Streamlit, so it can be tested on its own.
"""
from collections import Counter
from pathlib import Path

import pandas as pd

from collect_reviews import flatten
from sentiment_predictor import predict

ROOT = Path(__file__).parent
CLEAN_PATH = ROOT / "data" / "processed" / "steam_reviews_clean.csv"
GAMES_PATH = ROOT / "data" / "raw" / "steam_games.csv"

SENTIMENTS = ["positive", "negative"]
LENGTH_BINS = [0, 1, 3, 10, 30, 100, 10**6]
LENGTH_LABELS = ["1 word", "2-3", "4-10", "11-30", "31-100", "100+"]
PLAYTIME_ORDER = ["low", "medium", "high", "very high"]
COLUMNS = ["review_id", "game", "game_short", "review", "clean_text", "sentiment", "created_at",
           "review_year", "n_words", "n_tokens", "playtime_at_review_h", "playtime_bin"]


def load_reviews(path=CLEAN_PATH):
    df = pd.read_csv(path, usecols=COLUMNS, parse_dates=["created_at"])
    df["clean_text"] = df["clean_text"].fillna("").astype(object)
    df["review"] = df["review"].fillna("").astype(object)
    return df


def load_games(path=GAMES_PATH):
    games = pd.read_csv(path)
    return games[["app_id", "game", "review_score_desc", "total_positive", "total_reviews"]]


def filter_reviews(df, games=None, years=None, sentiment="all"):
    """Rows for the chosen games (short names), year range (inclusive) and sentiment."""
    mask = pd.Series(True, index=df.index)
    if games is not None:
        mask &= df["game_short"].isin(list(games))
    if years is not None:
        mask &= df["review_year"].between(years[0], years[1])
    if sentiment in SENTIMENTS:
        mask &= df["sentiment"] == sentiment
    return df[mask]


def kpis(df):
    if df.empty:
        return {"reviews": 0, "positive_share": None, "median_words": None, "median_hours": None, "games": 0}
    return {
        "reviews": int(len(df)),
        "positive_share": float((df["sentiment"] == "positive").mean()),
        "median_words": float(df["n_words"].median()),
        "median_hours": float(df["playtime_at_review_h"].median()),
        "games": int(df["game_short"].nunique()),
    }


def sentiment_by_game(df):
    """One row per game and sentiment, with the count and the share inside that game."""
    counts = df.groupby(["game_short", "sentiment"]).size().rename("reviews").reset_index()
    counts["share"] = counts["reviews"] / counts.groupby("game_short")["reviews"].transform("sum")
    return counts


def positive_share_by_year(df, min_reviews=30):
    """Share of positive reviews per game and year; thin years are left out."""
    grouped = df.groupby(["game_short", "review_year"])["sentiment"].agg(
        reviews="size", positive_share=lambda s: (s == "positive").mean()).reset_index()
    return grouped[grouped["reviews"] >= min_reviews]


def length_buckets(df):
    """Share of each sentiment's reviews that falls in each length group."""
    bucket = pd.cut(df["n_words"], bins=LENGTH_BINS, labels=LENGTH_LABELS, include_lowest=True)
    counts = df.assign(length=bucket).groupby(["length", "sentiment"], observed=False).size()
    counts = counts.rename("reviews").reset_index()
    totals = counts.groupby("sentiment")["reviews"].transform("sum")
    counts["share"] = (counts["reviews"] / totals).fillna(0.0)
    return counts


def negative_share_by_playtime(df):
    grouped = df.groupby("playtime_bin")["sentiment"].agg(
        reviews="size", negative_share=lambda s: (s == "negative").mean()).reset_index()
    grouped["playtime_bin"] = pd.Categorical(grouped["playtime_bin"], PLAYTIME_ORDER, ordered=True)
    return grouped.sort_values("playtime_bin")


GENERIC_TERMS = ("game", "get", "make", "one", "time", "go", "play", "like")


def top_terms(df, n=12, skip=GENERIC_TERMS):
    """Most common cleaned words per sentiment, as the share of reviews containing them."""
    rows = []
    for sentiment in SENTIMENTS:
        texts = df.loc[df["sentiment"] == sentiment, "clean_text"]
        if texts.empty:
            continue
        counter = Counter()
        for text in texts:
            counter.update(set(text.split()))
        for term, count in [(t, c) for t, c in counter.most_common(n + len(skip)) if t not in skip][:n]:
            rows.append({"sentiment": sentiment, "term": term, "reviews": count, "share": count / len(texts)})
    return pd.DataFrame(rows, columns=["sentiment", "term", "reviews", "share"])


def sample_reviews(df, n=8, seed=0):
    cols = ["game_short", "sentiment", "review", "n_words", "created_at"]
    return df[cols].sample(min(n, len(df)), random_state=seed) if len(df) else df[cols]


# ------------------------------------------------------------------ live reviews from Steam

def fetch_latest_reviews(client, app_id, game, limit=100):
    """The newest reviews of a game, positive and negative mixed, newest first."""
    rows, seen, cursor = [], set(), "*"
    while len(rows) < limit:
        page = client.fetch_reviews(app_id, 0, cursor=cursor, page_size=min(100, limit - len(rows)))
        reviews = (page or {}).get("reviews") or []
        if not reviews:
            break
        for raw in reviews:
            row = flatten(raw, app_id, game)
            if row["review_id"] not in seen:
                seen.add(row["review_id"])
                rows.append(row)
        next_cursor = page.get("cursor")
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
    return rows[:limit]


def score_live_reviews(model, rows):
    """Predict each fetched review and compare with what the reviewer actually clicked."""
    out = []
    for row in rows:
        result = predict(model, row["review"])
        out.append({
            "posted": row["created_at"],
            "review": row["review"],
            "actual": row["sentiment"],
            "predicted": result.sentiment,
            "probability_positive": None if result.probability_positive is None
            else round(result.probability_positive, 3),
            "confident": result.confident,
            "correct": None if result.sentiment == "unknown" else result.sentiment == row["sentiment"],
        })
    return pd.DataFrame(out, columns=["posted", "review", "actual", "predicted", "probability_positive",
                                      "confident", "correct"])


def live_summary(scored):
    judged = scored[scored["predicted"] != "unknown"]
    sure = judged[judged["confident"].astype(bool)]
    return {
        "fetched": int(len(scored)),
        "judged": int(len(judged)),
        "unknown": int(len(scored) - len(judged)),
        "actual_positive_share": float((scored["actual"] == "positive").mean()) if len(scored) else None,
        "predicted_positive_share": float((judged["predicted"] == "positive").mean()) if len(judged) else None,
        "accuracy": float(judged["correct"].astype(bool).mean()) if len(judged) else None,
        "confident": int(len(sure)),
        "confident_accuracy": float(sure["correct"].astype(bool).mean()) if len(sure) else None,
    }


# ------------------------------------------------------------------ extra views for the web dashboard

def median_words_by_game(df):
    """Median review length per game and sentiment."""
    return (df.groupby(["game_short", "sentiment"])["n_words"].median()
            .rename("median_words").reset_index())


def reviews_by_year(df):
    """Number of reviews per year and sentiment."""
    return df.groupby(["review_year", "sentiment"]).size().rename("reviews").reset_index()


SORTS = {
    "newest": ("created_at", False),
    "oldest": ("created_at", True),
    "longest": ("n_words", False),
    "shortest": ("n_words", True),
    "most_played": ("playtime_at_review_h", False),
}


EXPORT_COLUMNS = ["review_id", "game", "sentiment", "review", "clean_text", "n_words", "playtime_at_review_h",
                  "created_at"]


def matching_reviews(df, query="", games=None, years=None, sentiment="all", min_words=None, max_words=None,
                     sort="newest"):
    """Every review that passes the filters and the text search, sorted.

    The search is a plain case-insensitive match on the original review text;
    several words must all be present.
    """
    data = filter_reviews(df, games, years, sentiment)
    if min_words is not None:
        data = data[data["n_words"] >= min_words]
    if max_words is not None:
        data = data[data["n_words"] <= max_words]
    for word in str(query or "").lower().split():
        data = data[data["review"].str.lower().str.contains(word, regex=False)]
    column, ascending = SORTS.get(sort, SORTS["newest"])
    return data.sort_values(column, ascending=ascending, kind="stable")


def search_reviews(df, query="", games=None, years=None, sentiment="all", min_words=None, max_words=None,
                   sort="newest", page=1, page_size=25):
    """Filter, search and page the reviews. Returns (total matches, rows of the requested page)."""
    data = matching_reviews(df, query, games, years, sentiment, min_words, max_words, sort)
    page, page_size = max(1, int(page)), max(1, min(100, int(page_size)))
    start = (page - 1) * page_size
    return int(len(data)), data.iloc[start:start + page_size]


def reviews_csv(df, **filters):
    """The matching reviews as CSV text (all of them, not one page)."""
    data = matching_reviews(df, **filters)[EXPORT_COLUMNS]
    return data.to_csv(index=False, date_format="%Y-%m-%d", lineterminator="\r\n")
