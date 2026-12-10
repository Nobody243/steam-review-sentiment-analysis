"""Side experiment: would a linear SVM beat the improved logistic regression?

Same data, same split and same two TF-IDF views as section 18 of notebook 3.
The SVM's C is chosen on the validation set; the test set is only scored at
the end. The result is written to models/svm_experiment.json.

Run from the project root:  python experiments/svm_vs_logistic.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import text_preprocessing as tp  # noqa: E402

SVM_C = [0.03, 0.1, 0.3, 1.0]
LOGISTIC_C = 3


def documents(frame):
    return [tp.model_input(review, clean)
            for review, clean in zip(frame["review"].fillna(""), frame["clean_text"].fillna(""))]


def two_views():
    return FeatureUnion([
        ("clean", TfidfVectorizer(preprocessor=tp.clean_part, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("raw", TfidfVectorizer(preprocessor=tp.light_part, token_pattern=r"(?u)\b\w+\b|[!?]+",
                                ngram_range=(1, 3), min_df=2, sublinear_tf=True)),
    ])


def scores(y_true, y_pred):
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision": round(float(precision_score(y_true, y_pred)), 4),
            "recall": round(float(recall_score(y_true, y_pred)), 4),
            "f1": round(float(f1_score(y_true, y_pred)), 4)}


def main():
    data = pd.read_csv(ROOT / "data" / "processed" / "steam_reviews_clean.csv")
    train, rest = train_test_split(data, test_size=0.40, random_state=42, stratify=data["label"])
    val, test = train_test_split(rest, test_size=0.50, random_state=42, stratify=rest["label"])
    extra = pd.read_csv(ROOT / "data" / "processed" / "steam_reviews_extra_clean.csv")

    fit_docs = documents(train) + documents(extra)
    y_fit = np.r_[train["label"].values, extra["label"].values]
    features = two_views().fit(fit_docs)
    x_fit, x_val, x_test = (features.transform(d) for d in (fit_docs, documents(val), documents(test)))
    print(f"training reviews {len(fit_docs):,} | features {x_fit.shape[1]:,}", flush=True)

    result = {"training_reviews": len(fit_docs), "test_reviews": len(test), "models": []}

    def run(name, model, c):
        start = time.time()
        model.fit(x_fit, y_fit)
        row = {"model": name, "C": c, "validation": scores(val["label"], model.predict(x_val)),
               "test": scores(test["label"], model.predict(x_test)), "fit_seconds": round(time.time() - start)}
        result["models"].append(row)
        print(f"{name:<20} C={c:<5} val {row['validation']['accuracy']:.4f}  test {row['test']['accuracy']:.4f}  "
              f"({row['fit_seconds']}s)", flush=True)
        return row

    logistic = run("Logistic regression", LogisticRegression(C=LOGISTIC_C, max_iter=3000), LOGISTIC_C)
    svm_rows = [run("Linear SVM", LinearSVC(C=c), c) for c in SVM_C]
    best_svm = max(svm_rows, key=lambda r: r["validation"]["accuracy"])

    result["best_svm_C"] = best_svm["C"]
    result["test_accuracy_gain_of_svm"] = round(best_svm["test"]["accuracy"] - logistic["test"]["accuracy"], 4)
    result["validation_accuracy_gain_of_svm"] = round(
        best_svm["validation"]["accuracy"] - logistic["validation"]["accuracy"], 4)
    (ROOT / "models" / "svm_experiment.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"best SVM C = {best_svm['C']} (chosen on validation) | test gain over logistic regression: "
          f"{result['test_accuracy_gain_of_svm'] * 100:+.2f} points")


if __name__ == "__main__":
    main()
