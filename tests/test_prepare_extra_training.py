"""Tests for the cleaning of the extra training reviews (no files, no network)."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from prepare_extra_training import prepare  # noqa: E402


def test_prepare_removes_overlap_duplicates_and_empty_text():
    extra = pd.DataFrame({
        "review_id": ["1", "2", "2", "3", "4", "5"],
        "app_id": [730] * 6, "game": ["Counter-Strike 2"] * 6,
        "review": ["Great game", "Crashes a lot", "Crashes a lot", "!!!", "in the main set", "juego bueno"],
        "sentiment": ["positive", "negative", "negative", "positive", "positive", "positive"],
        "language": ["english", "english", "english", "english", "english", "spanish"],
        "created_at": ["2026-01-01"] * 6,
    })
    cleaned, report = prepare(extra, main_ids={"4"})
    assert cleaned["review_id"].tolist() == ["1", "2"]       # duplicate, overlap, empty and non-English removed
    assert cleaned["label"].tolist() == [1, 0]
    assert cleaned["clean_text"].tolist() == ["great game", "crash lot"]
    assert report["collected"] == 6 and report["at least one real word"] == 2


def test_prepare_never_keeps_a_main_dataset_review():
    extra = pd.DataFrame({"review_id": [10, 11], "review": ["good", "bad"], "sentiment": ["positive", "negative"]})
    cleaned, _ = prepare(extra, main_ids={"10", "11"})
    assert cleaned.empty
