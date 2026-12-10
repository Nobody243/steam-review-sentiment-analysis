"""Clean the extra reviews collected for training only.

The main dataset (data/raw, 36,000 reviews) is the one that is explored, cleaned and
split into training, validation and test sets in the notebooks. To give the model more
examples to learn from, a second, larger collection was made with the same script:

    python collect_reviews.py --per-class 15000 --out-dir data/raw_extra

This script cleans that collection with the same rules as notebook 2 and removes every
review that is already in the main dataset, so no validation or test review can leak
into the extra training data.

    python prepare_extra_training.py
"""
from pathlib import Path

import pandas as pd

from text_preprocessing import clean_text

ROOT = Path(__file__).parent
MAIN_RAW = ROOT / "data" / "raw" / "steam_reviews_raw.csv"
EXTRA_RAW = ROOT / "data" / "raw_extra" / "steam_reviews_raw.csv"
OUT = ROOT / "data" / "processed" / "steam_reviews_extra_clean.csv"
KEEP = ["review_id", "app_id", "game", "review", "clean_text", "sentiment", "label", "created_at"]


def prepare(extra, main_ids):
    """Return the cleaned extra reviews and a small report of what was removed."""
    report = {"collected": len(extra)}
    if "language" in extra.columns:
        extra = extra[extra["language"] == "english"]
    extra = extra.drop_duplicates("review_id")
    report["after duplicates and language"] = len(extra)
    extra = extra[~extra["review_id"].astype(str).isin(main_ids)]
    report["not in the main dataset"] = len(extra)
    extra = extra[extra["review"].notna()].copy()
    extra["clean_text"] = extra["review"].map(clean_text)
    extra = extra[extra["clean_text"].str.len() > 0].copy()
    report["at least one real word"] = len(extra)
    extra["label"] = (extra["sentiment"] == "positive").astype(int)
    return extra[[c for c in KEEP if c in extra.columns]], report


def main():
    main_ids = set(pd.read_csv(MAIN_RAW, usecols=["review_id"])["review_id"].astype(str))
    cleaned, report = prepare(pd.read_csv(EXTRA_RAW), main_ids)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(OUT, index=False, encoding="utf-8-sig")
    for step, n in report.items():
        print(f"{step:32s} {n:>8,}")
    print(f"positive share: {cleaned['label'].mean():.1%}   saved to {OUT}")


if __name__ == "__main__":
    main()
