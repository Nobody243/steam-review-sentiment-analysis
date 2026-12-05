"""Steam review sentiment dashboard.

Run with:  streamlit run app.py
"""
from pathlib import Path

import altair as alt
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import dashboard_data as dd
from collect_reviews import SteamClient
from sentiment_predictor import load_info, load_model, predict, predict_many

ROOT = Path(__file__).parent
FIGURES = ROOT / "reports" / "figures" / "model"
POSITIVE, NEGATIVE, GREY, INK = "#257de0", "#f47230", "#9c9c9c", "#1f2a44"
SENTIMENT_SCALE = alt.Scale(domain=["positive", "negative"], range=[POSITIVE, NEGATIVE])
MAX_BATCH = 2000
GAME_ORDER = ["CS2", "Cyberpunk 2077", "Starfield", "Elden Ring", "PUBG", "No Man's Sky"]
SHORT_NAMES = {"Counter-Strike 2": "CS2", "ELDEN RING": "Elden Ring", "PUBG: BATTLEGROUNDS": "PUBG"}
PAGES = ["Overview", "Predict a review", "Many reviews at once", "Live from Steam", "Model performance"]

EXAMPLES = {
    "Happy": "Absolutely loved it, the story is a masterpiece and I can't stop playing!",
    "Angry": "Crashes every ten minutes. Refunded. Do NOT buy this broken mess.",
    "Mixed": "It's not bad, but it's not good either.",
    "Slang": "gg peak game 10/10",
}

st.set_page_config(page_title="Sentiment Analysis of Steam Game Reviews", layout="wide")
st.markdown(
    """<style>
    .block-container {padding-top: 2.2rem; max-width: 1250px;}
    div[data-testid="stMetric"] {background: #f4f6fa; border: 1px solid #dfe5ee; border-radius: 12px; padding: 14px 18px;}
    div[data-testid="stMetricLabel"] p {font-size: 0.9rem; color: #4a5568;}
    </style>""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ cached loaders

@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_info():
    return load_info()


@st.cache_data
def get_reviews():
    return dd.load_reviews()


@st.cache_data
def get_games():
    games = dd.load_games()
    games["game_short"] = games["game"].replace(SHORT_NAMES)
    games["positive_share"] = games["total_positive"] / games["total_reviews"]
    return games


@st.cache_data(ttl=300, show_spinner=False)
def get_live_reviews(app_id, game, limit):
    return dd.fetch_latest_reviews(SteamClient(pause=0.2, max_retries=2), app_id, game, limit)


# ------------------------------------------------------------------ chart helpers

def style(chart, height=280):
    return (chart.properties(height=height)
            .configure_view(stroke=None)
            .configure_axis(labelFontSize=12, titleFontSize=12, labelColor="#4a5568", titleColor="#4a5568",
                            gridColor="#e8ecf2", domainColor="#c5cdd9", tickColor="#c5cdd9")
            .configure_legend(labelFontSize=12, title=None, orient="top"))


def show(chart, height=280):
    st.altair_chart(style(chart, height), use_container_width=True)


def pct(value, digits=0):
    return "–" if value is None or pd.isna(value) else f"{value:.{digits}%}"


def contribution_chart(contributions, top=10):
    """Horizontal bars: which words pushed the prediction, and which way."""
    data = contributions.head(top).iloc[::-1]
    colors = [POSITIVE if v > 0 else NEGATIVE for v in data["contribution"]]
    fig, ax = plt.subplots(figsize=(7, 0.38 * len(data) + 1))
    ax.barh(data["term"], data["contribution"], color=colors, height=0.65)
    ax.axvline(0, color="#444444", linewidth=1)
    limit = max(abs(data["contribution"]).max() * 1.15, 0.05)
    ax.set_xlim(-limit, limit)
    ax.set_xlabel("← pushes towards negative        pushes towards positive →", fontsize=9, color="#555555")
    ax.tick_params(axis="y", length=0, labelsize=10)
    ax.tick_params(axis="x", labelsize=8, colors="#777777")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    fig.tight_layout()
    return fig


def split_bar(share_positive, left_label="positive", right_label="negative"):
    fig, ax = plt.subplots(figsize=(7, 0.8))
    ax.barh([0], [share_positive], color=POSITIVE, height=0.6)
    ax.barh([0], [1 - share_positive], left=[share_positive], color=NEGATIVE, height=0.6)
    if share_positive > 0.1:
        ax.text(share_positive / 2, 0, f"{share_positive:.0%} {left_label}", ha="center", va="center",
                color="white", fontweight="bold")
    if share_positive < 0.9:
        ax.text(share_positive + (1 - share_positive) / 2, 0, f"{1 - share_positive:.0%} {right_label}",
                ha="center", va="center", color="white", fontweight="bold")
    ax.set_xlim(0, 1); ax.axis("off"); fig.tight_layout()
    return fig


# ------------------------------------------------------------------ page: overview

def page_overview():
    st.header("Overview of the dataset")
    st.caption("34,817 cleaned Steam reviews that we collected ourselves. Use the filters to explore them.")

    reviews = get_reviews()
    years = (int(reviews["review_year"].min()), int(reviews["review_year"].max()))
    f1, f2, f3 = st.columns([2.2, 1.6, 1.2])
    games = f1.multiselect("Games", GAME_ORDER, default=GAME_ORDER)
    year_range = f2.slider("Years", years[0], years[1], years)
    sentiment = f3.radio("Sentiment", ["all", "positive", "negative"], horizontal=True)

    data = dd.filter_reviews(reviews, games, year_range, sentiment)
    if data.empty:
        st.info("No reviews match these filters. Pick at least one game.")
        return

    k = dd.kpis(data)
    a, b, c, d = st.columns(4)
    a.metric("Reviews", f"{k['reviews']:,}")
    b.metric("Positive", pct(k["positive_share"]))
    c.metric("Median review length", f"{k['median_words']:.0f} words")
    d.metric("Median hours played", f"{k['median_hours']:.0f} h")
    st.caption("Our sample is balanced on purpose (about half positive, half negative for every game), "
               "so the model cannot score well by always guessing one class.")

    left, right = st.columns(2)
    with left:
        st.subheader("How the games are rated on Steam")
        steam = get_games()
        steam = steam[steam["game_short"].isin(games)]
        bars = alt.Chart(steam).mark_bar(color=POSITIVE, cornerRadiusEnd=4, height=22).encode(
            x=alt.X("positive_share:Q", title="Positive share of all Steam reviews",
                    axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("game_short:N", sort="-x", title=None),
            tooltip=[alt.Tooltip("game:N", title="Game"), alt.Tooltip("positive_share:Q", format=".1%", title="Positive"),
                     alt.Tooltip("total_reviews:Q", format=",", title="Reviews on Steam"),
                     alt.Tooltip("review_score_desc:N", title="Steam label")])
        labels = bars.mark_text(align="left", dx=5, color=INK, fontSize=12).encode(
            text=alt.Text("positive_share:Q", format=".0%"))
        show(bars + labels, 250)
        st.caption("The real mix on Steam, from all reviews of each game. Very different from our balanced sample.")

    with right:
        st.subheader("Negative reviews are longer")
        if sentiment == "all":
            buckets = dd.length_buckets(data)
            chart = alt.Chart(buckets).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X("length:N", sort=dd.LENGTH_LABELS, title="Words in the review", axis=alt.Axis(labelAngle=0)),
                xOffset=alt.XOffset("sentiment:N", sort=["positive", "negative"]),
                y=alt.Y("share:Q", title="Share of that sentiment's reviews", axis=alt.Axis(format="%")),
                color=alt.Color("sentiment:N", scale=SENTIMENT_SCALE),
                tooltip=[alt.Tooltip("sentiment:N", title="Sentiment"), alt.Tooltip("length:N", title="Length"),
                         alt.Tooltip("share:Q", format=".1%", title="Share"),
                         alt.Tooltip("reviews:Q", format=",", title="Reviews")])
            show(chart, 250)
            st.caption("Happy players write one or two words. Unhappy players explain.")
        else:
            st.info("Choose “all” under Sentiment to compare positive and negative reviews.")

    st.subheader("The words each side uses")
    terms = dd.top_terms(data, n=12)
    cols = st.columns(2)
    for column, name, color in ((cols[0], "positive", POSITIVE), (cols[1], "negative", NEGATIVE)):
        part = terms[terms["sentiment"] == name]
        with column:
            if part.empty:
                st.info(f"No {name} reviews in this selection.")
                continue
            chart = alt.Chart(part).mark_bar(color=color, cornerRadiusEnd=4).encode(
                x=alt.X("share:Q", title=f"Share of {name} reviews containing the word", axis=alt.Axis(format="%")),
                y=alt.Y("term:N", sort="-x", title=None),
                tooltip=[alt.Tooltip("term:N", title="Word"), alt.Tooltip("share:Q", format=".1%", title="In reviews"),
                         alt.Tooltip("reviews:Q", format=",", title="Reviews")])
            show(chart, 330)
    st.caption("Words after cleaning (base forms, stop words and a few everyday words such as “game” and “play” removed). “not” and “no” were kept on purpose, "
               "and they lead the negative side.")

    left, right = st.columns([1, 1.4])
    with left:
        st.subheader("New players complain most")
        play = dd.negative_share_by_playtime(data)
        if sentiment == "all" and not play.empty:
            play = play.assign(playtime_bin=play["playtime_bin"].astype(str))
            bars = alt.Chart(play).mark_bar(color=NEGATIVE, cornerRadiusEnd=4, size=46).encode(
                x=alt.X("playtime_bin:N", sort=dd.PLAYTIME_ORDER, title="Hours played when reviewing (four equal groups)",
                        axis=alt.Axis(labelAngle=0)),
                y=alt.Y("negative_share:Q", title="Negative share", axis=alt.Axis(format="%"),
                        scale=alt.Scale(domain=[0, 1])),
                tooltip=[alt.Tooltip("playtime_bin:N", title="Playtime group"),
                         alt.Tooltip("negative_share:Q", format=".1%", title="Negative"),
                         alt.Tooltip("reviews:Q", format=",", title="Reviews")])
            labels = bars.mark_text(dy=-8, color=INK, fontSize=12).encode(
                text=alt.Text("negative_share:Q", format=".0%"))
            show(bars + labels, 260)
            st.caption("low = under 15 hours, medium = 15 to 61, high = 61 to 192, very high = over 192.")
        else:
            st.info("Choose “all” under Sentiment to see this chart.")
    with right:
        st.subheader("A few reviews from this selection")
        if st.button("Show different ones"):
            st.session_state["sample_seed"] = st.session_state.get("sample_seed", 0) + 1
        sample = dd.sample_reviews(data, 6, st.session_state.get("sample_seed", 0)).rename(columns={
            "game_short": "game", "n_words": "words", "created_at": "posted"})
        sample["posted"] = sample["posted"].dt.date
        st.dataframe(sample[["game", "sentiment", "review", "words", "posted"]], hide_index=True,
                     use_container_width=True, height=250)


# ------------------------------------------------------------------ page: single prediction

def show_prediction(result):
    if result.sentiment == "unknown":
        st.warning(
            "Not enough to go on. After cleaning, this review has no word the model knows "
            "(for example only symbols, numbers, or another language), so it is not guessed."
        )
        return

    positive = result.sentiment == "positive"
    label = "Positive: recommended" if positive else "Negative: not recommended"
    (st.success if positive else st.error)(f"**{label}**")

    left, right = st.columns(2)
    left.metric("Chance the review is positive", f"{result.probability_positive:.0%}")
    right.metric("Model confidence", f"{result.confidence:.0%}")
    st.progress(result.probability_positive)
    if result.confidence < 0.65:
        st.caption("The model is unsure about this one: the review has signals in both directions.")


def page_single(model):
    st.header("Predict a review")
    st.caption("Type a game review and the model predicts whether the player recommends the game.")
    left, right = st.columns([1, 1], gap="large")
    with left:
        st.caption("Try one of these:")
        for column, (name, text) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
            if column.button(name, use_container_width=True):
                st.session_state["review_text"] = text
        review = st.text_area("Review", key="review_text", height=160,
                              placeholder="e.g. Great story but the game crashes all the time...")
        st.button("Predict sentiment", type="primary")
        result = predict(model, review) if review.strip() else None
        if result is not None:
            show_prediction(result)
        else:
            st.info("Type a review, or press one of the examples.")
    with right:
        if result is not None and result.sentiment != "unknown":
            st.markdown("**Why the model said this**")
            st.pyplot(contribution_chart(result.contributions), use_container_width=True)
            st.caption("Each bar is a word or word pair from the review. Blue pushed the prediction towards positive, "
                       "orange towards negative. The longer the bar, the stronger the push.")
            with st.expander("What the model actually read (after cleaning)"):
                st.code(result.cleaned, language=None)
                st.caption("Lowercased, stop words removed (but 'not' and 'no' kept), words reduced to their base "
                           "form, and scores such as 9/10 replaced with a token.")


# ------------------------------------------------------------------ page: batch

def page_batch(model):
    st.header("Many reviews at once")
    source = st.radio("Where are the reviews?", ["Paste them (one per line)", "Upload a CSV file"], horizontal=True)

    reviews = []
    if source.startswith("Paste"):
        text = st.text_area("Reviews, one per line", height=180,
                            placeholder="good game\nwaste of money\nnot bad at all")
        reviews = [line.strip() for line in text.splitlines() if line.strip()]
    else:
        file = st.file_uploader("CSV file with a column of review text", type="csv")
        if file is not None:
            try:
                table = pd.read_csv(file)
            except Exception as error:          # unreadable or empty file
                st.error(f"Could not read that file: {error}")
                return
            text_columns = [c for c in table.columns if table[c].dtype == object or str(table[c].dtype) == "string"]
            if not text_columns:
                st.error("That file has no text column.")
                return
            default = text_columns.index("review") if "review" in text_columns else 0
            column = st.selectbox("Which column holds the review text?", text_columns, index=default)
            reviews = table[column].dropna().astype(str).tolist()

    if not reviews:
        return
    if len(reviews) > MAX_BATCH:
        st.info(f"Using the first {MAX_BATCH:,} of {len(reviews):,} reviews.")
        reviews = reviews[:MAX_BATCH]

    results = predict_many(model, reviews)
    counts = results["sentiment"].value_counts()
    n_pos, n_neg, n_unknown = (int(counts.get(k, 0)) for k in ("positive", "negative", "unknown"))

    a, b, c = st.columns(3)
    a.metric("Positive", n_pos)
    b.metric("Negative", n_neg)
    c.metric("Could not judge", n_unknown)
    if n_pos + n_neg:
        st.pyplot(split_bar(n_pos / (n_pos + n_neg)), use_container_width=True)

    st.dataframe(results, use_container_width=True, hide_index=True)
    st.download_button("Download results as CSV", results.to_csv(index=False).encode("utf-8"),
                       file_name="sentiment_predictions.csv", mime="text/csv")


# ------------------------------------------------------------------ page: live

def page_live(model):
    st.header("Live from Steam")
    st.caption("Fetch the newest reviews of a game from Steam right now, let the model read them, "
               "and compare its predictions with what the players actually clicked.")

    games = get_games()
    a, b, c = st.columns([2, 1.4, 1])
    name = a.selectbox("Game", games["game"].tolist())
    limit = b.select_slider("How many of the newest reviews", [50, 100, 200, 300], value=100)
    c.write("")
    c.write("")
    if c.button("Fetch latest reviews", type="primary", use_container_width=True):
        st.session_state["live_request"] = (name, limit)

    request = st.session_state.get("live_request")
    if request is None:
        st.info("Pick a game and press the button. This calls Steam's public review API; nothing is saved.")
        return

    name, limit = request
    app_id = int(games.loc[games["game"] == name, "app_id"].iloc[0])
    with st.spinner(f"Fetching the newest {limit} reviews of {name} from Steam..."):
        rows = get_live_reviews(app_id, name, limit)
    if not rows:
        st.error("Steam did not return any reviews. Check the internet connection and try again.")
        return

    scored = dd.score_live_reviews(model, rows)
    s = dd.live_summary(scored)
    newest, oldest = scored["posted"].max(), scored["posted"].min()
    st.subheader(name)
    st.caption(f"{s['fetched']} reviews posted between {oldest} and {newest} (UTC).")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Players who recommend it", pct(s["actual_positive_share"]))
    k2.metric("Model's estimate", pct(s["predicted_positive_share"]))
    k3.metric("Model accuracy on these", pct(s["accuracy"], 1))
    k4.metric("Could not judge", s["unknown"])

    left, right = st.columns([1, 1.5], gap="large")
    with left:
        st.markdown("**What players clicked**")
        st.pyplot(split_bar(s["actual_positive_share"]), use_container_width=True)
        if s["predicted_positive_share"] is not None:
            st.markdown("**What the model read from the text**")
            st.pyplot(split_bar(s["predicted_positive_share"]), use_container_width=True)
        st.caption("These reviews are Steam's natural mix, not our balanced sample, and none of them were used in "
                   "training. Reviews with no real words are left out of the model's estimate.")
    with right:
        only_wrong = st.toggle("Show only the reviews the model got wrong")
        table = scored.copy()
        table["result"] = table["correct"].map({True: "correct", False: "wrong"}).fillna("not judged")
        if only_wrong:
            table = table[table["result"] == "wrong"]
        st.dataframe(table[["review", "actual", "predicted", "probability_positive", "result"]],
                     hide_index=True, use_container_width=True, height=380)
    st.download_button("Download these predictions as CSV", scored.to_csv(index=False).encode("utf-8"),
                       file_name="live_predictions.csv", mime="text/csv")


# ------------------------------------------------------------------ page: model

def page_model(info):
    st.header("Model performance")
    st.markdown(
        f"The model is **logistic regression on TF-IDF features** (single words and word pairs), trained on "
        f"**{info['trained_on_reviews']:,} Steam reviews** of six games. "
        "Scores below are on 6,964 reviews it never saw during training."
    )
    metrics = info["test_metrics"]
    for column, (name, key) in zip(st.columns(4), [("Accuracy", "accuracy"), ("Precision", "precision"),
                                                   ("Recall", "recall"), ("F1-score", "F1")]):
        column.metric(name, f"{metrics[key]:.1%}")
    st.caption("A model that always guesses the same class would score 50.5% accuracy on this data.")

    left, right = st.columns([1, 1.5], gap="large")
    for column, file, caption in ((left, "14_confusion_matrix.png", "Confusion matrix on the test set"),
                                  (right, "12_model_comparison.png", "The models we compared")):
        if (FIGURES / file).exists():
            column.image(str(FIGURES / file), caption=caption, use_container_width=True)
    for file, caption in (("11_logistic_weights.png", "The words the model relies on most"),
                          ("15_accuracy_breakdown.png", "Accuracy by game and by review length")):
        if (FIGURES / file).exists():
            st.image(str(FIGURES / file), caption=caption, use_container_width=True)

    left, right = st.columns(2, gap="large")
    left.markdown(
        """
**How a prediction is made**
1. The review is cleaned: lowercased, formatting and links removed, stop words dropped (negations such as *not* are kept), words reduced to their base form.
2. TF-IDF turns the cleaned text into numbers. Rare, telling words get a high weight; words found everywhere (like *game*) get a low one.
3. Logistic regression adds up the weight of every word and passes the total through the sigmoid function to get a probability between 0 and 1.
4. At 0.5 or above the review is called positive.
"""
    )
    right.markdown(
        """
**Limits**
- It was trained on reviews of six big games. Words that belong to one game may not carry over to others.
- It cannot detect sarcasm. "Great, another crash" may be read as positive.
- It was trained on an equal mix of positive and negative reviews; real Steam reviews are mostly positive.
"""
    )


# ------------------------------------------------------------------ main

def main():
    try:
        model, info = get_model(), get_info()
    except FileNotFoundError:
        st.error("The saved model was not found. Run notebooks/03_features_and_models.ipynb first to create it.")
        st.stop()

    with st.sidebar:
        st.title("Steam Review Sentiment")
        st.caption("Does the player recommend the game? Predicted from the review text.")
        page = st.radio("Page", PAGES, label_visibility="collapsed")
        st.divider()
        st.markdown("**Model on unseen reviews**")
        m = info["test_metrics"]
        st.markdown(f"Accuracy **{m['accuracy']:.1%}**  \nPrecision **{m['precision']:.1%}**  \n"
                    f"Recall **{m['recall']:.1%}**  \nF1-score **{m['F1']:.1%}**")
        st.divider()
        st.caption("CSC487 Introduction to Data Science · Bahria University · Semester project")

    if page == "Overview":
        try:
            page_overview()
        except FileNotFoundError:
            st.error("The cleaned dataset was not found. Run notebooks/02_preprocessing.ipynb first to create it.")
    elif page == "Predict a review":
        page_single(model)
    elif page == "Many reviews at once":
        page_batch(model)
    elif page == "Live from Steam":
        page_live(model)
    else:
        page_model(info)


main()
