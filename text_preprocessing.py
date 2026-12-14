"""
Text normalisation for Steam reviews (Lecture 5: NLP pre-processing).

Each step is its own small function so the notebook can show what it does,
and `clean_text()` chains them. The same function is used when training the
model and when the app scores a newly typed review, so both see identical text.

Steps: strip markup -> lowercase -> expand contractions -> handle numerals
       -> keep letters only -> shorten stretched words -> tokenise
       -> remove stop words (keeping negations) -> lemmatise
"""

import re
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer


def ensure_nltk_data():
    """Download the NLTK word lists once if this machine does not have them."""
    for path, name in (("corpora/stopwords", "stopwords"), ("corpora/wordnet.zip", "wordnet")):
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


ensure_nltk_data()

# Negation words flip the meaning of a review ("not good"), so they are kept
# even though standard stop-word lists remove them.
NEGATIONS = {"no", "not", "nor", "never", "none", "nothing", "neither", "cannot"}
STOP_WORDS = set(stopwords.words("english")) - NEGATIONS

_lemmatizer = WordNetLemmatizer()
_stemmer = PorterStemmer()

_TAG = re.compile(r"\[/?[a-z0-9*]+(?:=[^\]]*)?\]", re.IGNORECASE)   # Steam tags: [h1], [b], [url=...]
_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_SCORE = re.compile(r"\b(\d{1,3})\s*/\s*10\b")
_REPEAT = re.compile(r"(.)\1{2,}")


def strip_markup(text):
    """Remove Steam formatting tags and web links; turn line breaks into spaces."""
    text = _TAG.sub(" ", text)
    text = _URL.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()


def expand_contractions(text):
    """don't -> do not, can't -> can not, won't -> will not (keeps the negation as its own word)."""
    text = text.replace("’", "'").replace("`", "'")
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"n't\b", " not", text)
    return re.sub(r"\b(dont|doesnt|didnt|isnt|wasnt|cant|wont|couldnt|shouldnt|wouldnt)\b",
                  lambda m: {"cant": "can", "wont": "will"}.get(m.group(1), m.group(1)[:-2]) + " not", text)


def handle_numerals(text):
    """Scores such as 10/10 carry sentiment, so they become words; other digits are dropped."""
    def score_word(match):
        value = int(match.group(1))
        return " scorehigh " if value >= 7 else " scorelow " if value <= 4 else " scoremid "
    return re.sub(r"\d+", " ", _SCORE.sub(score_word, text))


def keep_letters(text):
    """Drop punctuation, symbols, emoji and non-English characters."""
    return re.sub(r"[^a-z ]", " ", text)


def shorten_repeats(text):
    """sooooo -> soo, so stretched words collapse to one form."""
    return _REPEAT.sub(r"\1\1", text)


def tokenize(text):
    """Split into word tokens."""
    return text.split()


def remove_stop_words(tokens):
    """Drop stop words and single letters, keeping negations."""
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]


@lru_cache(maxsize=200_000)
def lemmatize_word(word):
    """Dictionary form of a word: tried as a noun (bugs -> bug), then as a verb (wasted -> waste)."""
    if word.endswith("ss"):      # boss, pass, less: already base forms
        return word
    for pos in ("n", "v"):
        lemma = _lemmatizer.lemmatize(word, pos)
        if lemma != word:
            return lemma
    return word


@lru_cache(maxsize=200_000)
def stem_word(word):
    """Porter stem, for comparison with lemmatisation (not used in the final pipeline)."""
    return _stemmer.stem(word)


def lemmatize(tokens):
    return [lemmatize_word(t) for t in tokens]


def clean_tokens(text):
    """Full pipeline: raw review text -> list of cleaned tokens."""
    if not isinstance(text, str):
        return []
    text = strip_markup(text).lower()
    text = expand_contractions(text)
    text = handle_numerals(text)
    text = shorten_repeats(keep_letters(text))
    return lemmatize(remove_stop_words(tokenize(text)))


def clean_text(text):
    """Full pipeline: raw review text -> cleaned text ready for TF-IDF."""
    return " ".join(clean_tokens(text))


def pipeline_steps(text):
    """The same steps as clean_tokens(), but keeping the text after each one (for the dashboard)."""
    text = text if isinstance(text, str) else ""
    steps = [{"id": "raw", "text": text}]
    text = strip_markup(text)
    steps.append({"id": "markup", "text": text})
    text = text.lower()
    steps.append({"id": "lower", "text": text})
    text = expand_contractions(text)
    steps.append({"id": "contractions", "text": text})
    text = handle_numerals(text)
    steps.append({"id": "numerals", "text": re.sub(r"\s+", " ", text).strip()})
    text = shorten_repeats(keep_letters(text))
    tokens = tokenize(text)
    steps.append({"id": "letters", "text": " ".join(tokens)})
    kept = remove_stop_words(tokens)
    steps.append({"id": "stopwords", "text": " ".join(kept),
                  "removed": [t for t in tokens if t not in kept]})
    lemmas = lemmatize(kept)
    steps.append({"id": "lemmatise", "text": " ".join(lemmas),
                  "changed": [[a, b] for a, b in zip(kept, lemmas) if a != b]})
    return steps


# ------------------------------------------------------------------ input for the improved model
# The improved model reads each review twice: once fully cleaned (as above) and once only
# lightly cleaned, so that word forms, "!" and "?" and three-word phrases are not lost.
# Both versions travel in one string, joined by a separator that never occurs in a review.

SEPARATOR = "\x1f"


def light_text(text):
    """Light cleaning only: remove tags and links, lowercase. Keeps every word and ! ? marks."""
    return strip_markup(text).lower().replace(SEPARATOR, " ") if isinstance(text, str) else ""


def model_input(review, cleaned=None):
    """The string the saved model expects: cleaned text + separator + lightly cleaned text."""
    cleaned = clean_text(review) if cleaned is None else cleaned
    return f"{cleaned}{SEPARATOR}{light_text(review)}"


def clean_part(document):
    return document.split(SEPARATOR, 1)[0]


def light_part(document):
    parts = document.split(SEPARATOR, 1)
    return parts[1] if len(parts) > 1 else ""
