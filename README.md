# Sentiment Analysis of Steam Game Reviews

The project reads the text of a game review and predicts
whether the player recommends the game, then shows which words led to that answer.

Semester project for Introduction to Data Science (CSC487), Bahria University, Islamabad Campus, Fall 2026.

![The dashboard overview page](reports/figures/app/dashboard_overview.png)

## Results

All scores are on the same 6,964 test reviews, which were never used for training or tuning.

| Model | Accuracy | Precision | Recall | F-measure |
|---|---|---|---|---|
| Baseline (always one class) | 50.5% | 0.0% | 0.0% | 0.0% |
| Decision tree | 76.0% | 74.5% | 78.4% | 76.4% |
| k-NN (k = 51) | 79.4% | 76.0% | 85.4% | 80.5% |
| Logistic regression, first model | 85.7% | 86.1% | 84.8% | 85.4% |
| **Logistic regression, improved model** | **88.7%** | **89.4%** | **87.5%** | **88.4%** |
| Improved model, only when at least 80% sure (76.8% of reviews) | 95.2% | 96.0% | 94.1% | 95.1% |

The two headline numbers belong together: **88.7% on every review** and **95.2% on the three reviews in
four the model is sure about**. The other reviews still get an answer, marked as not confident.

The improved model differs from the first one in two ways. It reads a second, lightly cleaned copy of each
review, and it was trained on 139,235 more reviews collected for training only.

### Why not higher

- 46% of the test reviews have ten words or fewer.
- Some labels contradict their own text: "10/10" and "Absolutely amazing game!" are marked Not Recommended.
- More than half of the mistakes are mixed or sarcastic reviews where the model was under 70% sure.
- More data is no longer helping much. Each doubling of the training set now adds less than one point.

### Side experiment: linear SVM

We also tested a linear SVM on the same features and data
([experiments/svm_vs_logistic.py](experiments/svm_vs_logistic.py)). With C chosen on the validation set it
scored 88.66% on the test set against 88.67% for logistic regression, so it does not help. Logistic regression
stays as the model because it also gives a probability, which the confidence check needs. The full numbers are
in [models/svm_experiment.json](models/svm_experiment.json).

## The data

We collected the data ourselves from Steam's public review API with
[collect_reviews.py](collect_reviews.py).

- 36,000 English reviews of six games: Counter-Strike 2, Cyberpunk 2077, Starfield, Elden Ring,
  PUBG: Battlegrounds and No Man's Sky.
- Half positive and half negative, spread evenly over each game's lifetime (2013 to 2026).
- 23 columns per review. The reviewer's Steam ID is never saved.
- 34,817 reviews remain after cleaning.

## The dashboard

A React frontend on a FastAPI backend, with six pages:

| Page | What it does |
|---|---|
| Overview | Charts of the cleaned reviews, with filters for game, sentiment and year |
| Data explorer | Search, filter and sort every review, and download the result as CSV |
| Analyze a review | Type a review and see the prediction, the probability and the words behind it |
| Batch analysis | Paste many reviews or upload a CSV and score them all |
| Live from Steam | Fetch the newest reviews of a game and compare the model with what players clicked |
| Model performance | Scores, confusion matrix, model comparison and confidence levels |

![A typed review with its prediction and explanation](reports/figures/app/dashboard_analyze.png)

## Run it

Python 3.11 or newer is needed. The trained model and the built frontend are in the repository, so Node is
not required just to run the dashboard.

```bash
pip install -r requirements.txt
python api.py
```

Then open http://localhost:8000. The first run downloads a few small NLTK word lists.

To run the tests:

```bash
python -m pytest
```

To change the frontend:

```bash
cd frontend
npm install
npm run build
```

## Reproduce the work

1. `python collect_reviews.py` collects the 36,000 reviews into `data/raw`.
2. `notebooks/01_eda_raw.ipynb` explores the raw data.
3. `notebooks/02_preprocessing.ipynb` cleans it and writes `data/processed/steam_reviews_clean.csv`.
4. The extra training reviews are about 170 MB and are not in the repository. Rebuild them with:

   ```bash
   python collect_reviews.py --per-class 15000 --out-dir data/raw_extra
   python prepare_extra_training.py
   ```

   Steam returns different reviews over time, so the rebuilt set will not be identical to ours.
5. `notebooks/03_features_and_models.ipynb` builds the features, compares the models and saves the final one.

## Project layout

| Path | Purpose |
|---|---|
| `collect_reviews.py` | Collects reviews from the Steam API |
| `text_preprocessing.py` | Text cleaning rules, shared by the notebooks and the dashboard |
| `prepare_extra_training.py` | Cleans the extra reviews used for training only |
| `sentiment_predictor.py` | Prediction, probability, confidence check and explanation |
| `api.py`, `dashboard_data.py` | FastAPI backend of the dashboard |
| `frontend/` | React dashboard (`src`) and its built files (`dist`) |
| `notebooks/` | The three notebooks: exploration, preprocessing, models |
| `experiments/` | Side experiments that did not change the final model |
| `models/` | The trained model and its evaluation results |
| `data/` | The raw and cleaned datasets |
| `reports/` | Proposal, report (Word and PDF) and figures |
| `tests/` | 69 automated tests |
| `app.py` | An earlier Streamlit version of the frontend, kept for reference |

## Limitations

- The sample is balanced 50 / 50 on purpose. Real Steam reviews are mostly positive.
- The label is the reviewer's own click, and it does not always match the text.
- The model adds up word weights, so it cannot detect sarcasm.
- It was trained on six large games and on English reviews only.
- A mixed or neutral review is still forced into positive or negative.

## Notes

The review texts were written by Steam users and are included here for study purposes only.
The code is released under the [MIT licence](LICENSE).
