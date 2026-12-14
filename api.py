"""Web API and server for the sentiment dashboard.

Run with:  python api.py        then open http://localhost:8000

Serves the trained model and the cleaned dataset as JSON under /api, and the
built React app (frontend/dist) for everything else.
"""
import json
import time
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import dashboard_data as dd
from collect_reviews import SteamClient
from sentiment_predictor import confidence_level, load_info, load_model, predict
from text_preprocessing import pipeline_steps

ROOT = Path(__file__).parent
DIST = ROOT / "frontend" / "dist"
EVALUATION_PATH = ROOT / "models" / "evaluation.json"
GAME_ORDER = ["CS2", "Cyberpunk 2077", "Starfield", "Elden Ring", "PUBG", "No Man's Sky"]
SHORT_NAMES = {"Counter-Strike 2": "CS2", "ELDEN RING": "Elden Ring", "PUBG: BATTLEGROUNDS": "PUBG"}
MAX_BATCH = 2000
LIVE_CACHE_SECONDS = 300

app = FastAPI(title="Steam Review Sentiment API")
state = {}


def get(name):
    """Load heavy things once, on first use."""
    if name not in state:
        if name == "model":
            state[name] = load_model()
        elif name == "reviews":
            state[name] = dd.load_reviews()
        elif name == "games":
            games = dd.load_games()
            games["game_short"] = games["game"].replace(SHORT_NAMES)
            games["positive_share"] = games["total_positive"] / games["total_reviews"]
            state[name] = games
        elif name == "info":
            state[name] = load_info()
        elif name == "evaluation":
            state[name] = json.loads(EVALUATION_PATH.read_text(encoding="utf-8"))
        elif name == "live_cache":
            state[name] = {}
    return state[name]


def records(df):
    """DataFrame to JSON-safe list of dicts (NaN becomes null, dates become text)."""
    return json.loads(df.to_json(orient="records", date_format="iso"))


def parse_games(games):
    if games is None:
        return None
    return [g for g in games.split("|") if g]


def prediction_json(result, top=12):
    return {
        "review": result.review,
        "cleaned": result.cleaned,
        "sentiment": result.sentiment,
        "probability_positive": result.probability_positive,
        "confidence": result.confidence,
        "confident": result.confident,
        "confidence_level": confidence_level(),
        "contributions": records(result.contributions.head(top)) if len(result.contributions) else [],
    }


# ------------------------------------------------------------------ endpoints

@app.get("/api/meta")
def meta():
    reviews, info = get("reviews"), get("info")
    return {
        "games": GAME_ORDER,
        "steam_games": records(get("games")[["app_id", "game", "game_short"]]),
        "years": [int(reviews["review_year"].min()), int(reviews["review_year"].max())],
        "total_reviews": int(len(reviews)),
        "model": info,
    }


@app.get("/api/overview")
def overview(games: str | None = None, year_from: int | None = None, year_to: int | None = None,
             sentiment: str = "all"):
    reviews = get("reviews")
    years = None if year_from is None or year_to is None else (year_from, year_to)
    data = dd.filter_reviews(reviews, parse_games(games), years, sentiment)
    steam = get("games")
    chosen = parse_games(games)
    if chosen is not None:
        steam = steam[steam["game_short"].isin(chosen)]
    return {
        "kpis": dd.kpis(data),
        "steam_ratings": records(steam.sort_values("positive_share", ascending=False)),
        "length_buckets": records(dd.length_buckets(data)) if len(data) else [],
        "median_words": records(dd.median_words_by_game(data)),
        "top_terms": records(dd.top_terms(data, n=10)),
        "playtime": records(dd.negative_share_by_playtime(data).astype({"playtime_bin": str})),
        "by_year": records(dd.reviews_by_year(data)),
        "by_game": records(dd.sentiment_by_game(data)),
    }


@app.get("/api/reviews")
def reviews_search(q: str = "", games: str | None = None, year_from: int | None = None,
                   year_to: int | None = None, sentiment: str = "all", min_words: int | None = None,
                   max_words: int | None = None, sort: str = "newest", page: int = 1,
                   page_size: int = Query(25, ge=1, le=100)):
    years = None if year_from is None or year_to is None else (year_from, year_to)
    total, rows = dd.search_reviews(get("reviews"), q, parse_games(games), years, sentiment,
                                    min_words, max_words, sort, page, page_size)
    cols = ["review_id", "game_short", "sentiment", "review", "n_words", "playtime_at_review_h", "created_at"]
    return {"total": total, "page": max(1, page), "page_size": page_size, "rows": records(rows[cols])}


@app.get("/api/reviews.csv")
def reviews_download(q: str = "", games: str | None = None, year_from: int | None = None,
                     year_to: int | None = None, sentiment: str = "all", min_words: int | None = None,
                     max_words: int | None = None, sort: str = "newest"):
    """The same search as /api/reviews, but every matching review as a CSV file."""
    years = None if year_from is None or year_to is None else (year_from, year_to)
    text = dd.reviews_csv(get("reviews"), query=q, games=parse_games(games), years=years, sentiment=sentiment,
                          min_words=min_words, max_words=max_words, sort=sort)
    # the BOM makes Excel read the file as UTF-8
    return Response("\ufeff" + text, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="steam_reviews.csv"'})


class ReviewIn(BaseModel):
    review: str = Field("", max_length=20000)


class BatchIn(BaseModel):
    reviews: list[str] = Field(default_factory=list)


@app.post("/api/predict")
def predict_one(body: ReviewIn):
    return prediction_json(predict(get("model"), body.review))


@app.post("/api/preprocess")
def preprocess(body: ReviewIn):
    """Every cleaning step for one review, then the model's answer on the result."""
    result = prediction_json(predict(get("model"), body.review), top=6)
    return {"steps": pipeline_steps(body.review), "prediction": result}


@app.post("/api/predict-batch")
def predict_batch(body: BatchIn):
    reviews = [r for r in body.reviews if str(r).strip()]
    truncated = len(reviews) > MAX_BATCH
    rows = []
    for text in reviews[:MAX_BATCH]:
        r = predict(get("model"), text)
        rows.append({"review": r.review, "sentiment": r.sentiment, "probability_positive": r.probability_positive,
                     "confident": r.confident})
    counts = {k: sum(1 for r in rows if r["sentiment"] == k) for k in ("positive", "negative", "unknown")}
    counts["confident"] = sum(1 for r in rows if r["confident"])
    return {"rows": rows, "counts": counts, "truncated": truncated, "limit": MAX_BATCH}


@app.get("/api/live")
def live(app_id: int, limit: int = Query(100, ge=10, le=300)):
    games = get("games")
    match = games[games["app_id"] == app_id]
    if match.empty:
        raise HTTPException(404, "Unknown game")
    name = match["game"].iloc[0]
    cache, key = get("live_cache"), (app_id, limit)
    if key not in cache or time.time() - cache[key][0] > LIVE_CACHE_SECONDS:
        rows = dd.fetch_latest_reviews(SteamClient(pause=0.2, max_retries=2), app_id, name, limit)
        if not rows:
            raise HTTPException(502, "Steam did not return any reviews. Check the internet connection.")
        cache[key] = (time.time(), rows)
    fetched_at, rows = cache[key]
    scored = dd.score_live_reviews(get("model"), rows)
    return {
        "game": name,
        "steam_positive_share": float(match["positive_share"].iloc[0]),
        "fetched_at": fetched_at,
        "summary": dd.live_summary(scored),
        "rows": records(scored),
    }


@app.get("/api/model")
def model_details(top: int = Query(12, ge=5, le=30)):
    pipeline = get("model")
    vectorizer, classifier = pipeline.steps[0][1], pipeline.steps[-1][1]
    # A phrase seen in both views of the review has two weights; show the stronger one
    names = [name.split("__", 1)[-1] for name in vectorizer.get_feature_names_out()]
    weights = pd.DataFrame({"term": names, "weight": classifier.coef_[0]})
    weights = weights.loc[weights["weight"].abs().groupby(weights["term"]).idxmax()].set_index("term")["weight"]
    return {
        "info": get("info"),
        "evaluation": get("evaluation"),
        "top_positive": [{"term": t, "weight": float(w)} for t, w in weights.nlargest(top).items()],
        "top_negative": [{"term": t, "weight": float(w)} for t, w in weights.nsmallest(top).items()],
    }


# ------------------------------------------------------------------ the React app

if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def frontend(path: str):
        if path.startswith("api/"):
            raise HTTPException(404)
        file = (DIST / path).resolve()
        if path and file.is_file() and DIST.resolve() in file.parents:
            return FileResponse(file)
        return FileResponse(DIST / "index.html")


if __name__ == "__main__":
    import uvicorn
    print("Open http://localhost:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)
