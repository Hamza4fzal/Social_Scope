"""Sentiment, hashtag, engagement and text analysis of posts (Dataset B).

The ~190 raw emotion labels are too rare to study one by one, so cleaning
already grouped them into Positive / Negative / Neutral / Other (see config.py).
Text analysis is kept classic and simple: word counts and TF-IDF.
"""

import re
from collections import Counter

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

import config


def mapping_table(labels: pd.Series) -> pd.DataFrame:
    """Every raw label, how many posts use it, its group, and whether it is in the dictionary."""
    counts = labels.value_counts()
    keys = [" ".join(str(lab).split()).lower() for lab in counts.index]
    return pd.DataFrame({
        "label": counts.index, "posts": counts.to_numpy(),
        "group": [config.SENTIMENT_GROUPS.get(k, "Other") for k in keys],
        "in dictionary": [k in config.SENTIMENT_GROUPS for k in keys],
    })


def share_by(df: pd.DataFrame, row: str, top: int | None = None) -> pd.DataFrame:
    """% of each row's posts in each sentiment group (e.g. per platform). Rows add to 100."""
    if top:
        df = df[df[row].isin(df[row].value_counts().head(top).index)]
    table = (100 * pd.crosstab(df[row], df["sentiment_group"], normalize="index")).round(1)
    return table[[g for g in config.GROUP_ORDER if g in table.columns]]


def engagement_by(df: pd.DataFrame, group: str) -> pd.DataFrame:
    """Posts and average likes / retweets per group."""
    out = df.groupby(group).agg(posts=("Likes", "size"), avg_likes=("Likes", "mean"),
                                avg_retweets=("Retweets", "mean")).round(1)
    return out.sort_values("posts", ascending=False).reset_index()


def hashtag_table(df: pd.DataFrame) -> pd.DataFrame:
    """One row per hashtag. A post with 3 hashtags counts once for each of them."""
    tags = df.explode("hashtag_list").dropna(subset=["hashtag_list"])
    out = tags.groupby("hashtag_list").agg(
        posts=("Likes", "size"), avg_likes=("Likes", "mean"), avg_retweets=("Retweets", "mean"),
        main_sentiment=("sentiment_group", lambda s: s.value_counts().idxmax()))
    out = out.round(1).sort_values("posts", ascending=False)
    return out.rename_axis("hashtag").reset_index()


def words(text: str) -> list[str]:
    """Lower-case words with 3+ letters, minus common words such as 'the' and 'and'."""
    tokens = (w.strip("'") for w in re.findall(r"[a-z']+", str(text).lower()))
    return [w for w in tokens if len(w) >= 3 and w not in ENGLISH_STOP_WORDS]


def top_words(texts: pd.Series, n: int = 20) -> pd.DataFrame:
    counter = Counter()
    for t in texts:
        counter.update(words(t))
    return pd.DataFrame(counter.most_common(n), columns=["word", "count"])


def tfidf_classifier(texts: pd.Series, groups: pd.Series) -> pd.DataFrame:
    """Predict the sentiment group from the text.

    TF-IDF turns each post into word weights (common-everywhere words count less).
    With only ~730 posts we use 5-fold cross-validation: every post is predicted
    by a model that never saw it. Groups with < 10 posts are left out.
    """
    keep = groups.isin(groups.value_counts()[lambda c: c >= 10].index)
    X, y = texts[keep].astype(str), groups[keep]
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)

    def tfidf():
        return TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, sublinear_tf=True)

    models = {
        "Baseline: most common class": make_pipeline(tfidf(), DummyClassifier(strategy="most_frequent")),
        "Multinomial Naive Bayes": make_pipeline(tfidf(), MultinomialNB(alpha=0.5)),
        "Logistic Regression": make_pipeline(tfidf(), LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=config.RANDOM_STATE)),
    }
    rows = []
    for name, model in models.items():
        pred = cross_val_predict(model, X, y, cv=folds)
        rows.append({"model": name, "accuracy": round(accuracy_score(y, pred), 3),
                     "macro F1": round(f1_score(y, pred, average="macro", zero_division=0), 3)})
    return pd.DataFrame(rows)
