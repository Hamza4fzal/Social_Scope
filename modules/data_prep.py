"""Step 1 of the pipeline: load, check and clean both datasets.

    raw CSV -> read_csv -> missing_columns (check) -> clean_a / clean_b -> clean table

Each cleaning function also returns a short list of sentences describing
what it changed, so nothing happens to the data silently.
"""

import io
from pathlib import Path

import numpy as np
import pandas as pd

import config


class DataError(Exception):
    """A problem with a file, phrased so it can be shown to the user."""


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def find_file_a() -> Path | None:
    """Dataset A in data/raw (the pattern accepts 'behavior' and 'behavoir')."""
    matches = sorted(config.RAW_DIR.glob(config.FILE_A_PATTERN))
    return matches[0] if matches else None


def find_file_b() -> Path | None:
    """Dataset B in data/raw."""
    path = config.RAW_DIR / config.FILE_B_NAME
    return path if path.exists() else None


def read_csv(source) -> pd.DataFrame:
    """Read a CSV from a path or an uploaded file, with friendly error messages."""
    raw = source.read() if hasattr(source, "read") else Path(source).read_bytes()
    if not raw.strip():
        raise DataError("The file is empty.")
    for encoding in ("utf-8", "latin-1"):  # latin-1 can read any byte
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=encoding)
            break
        except UnicodeDecodeError:
            continue
        except pd.errors.ParserError as exc:
            raise DataError("This does not look like a valid CSV file.") from exc
    if df.empty:
        raise DataError("The file has a header but no rows.")
    return df


def missing_columns(df: pd.DataFrame, required: list[str]) -> list[str]:
    """Required columns that the file does not have (empty list = OK)."""
    return [c for c in required if c not in df.columns]


# ---------------------------------------------------------------------------
# Small cleaning helpers
# ---------------------------------------------------------------------------
def _text_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns
            if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])]


def strip_spaces(df: pd.DataFrame) -> pd.DataFrame:
    """'  Instagram ' -> 'Instagram' in every text column."""
    df = df.copy()
    for c in _text_columns(df):
        df[c] = df[c].map(lambda v: " ".join(v.split()) if isinstance(v, str) else v)
    return df


def fill_missing(df: pd.DataFrame, skip=()) -> tuple[pd.DataFrame, list[str]]:
    """Numbers -> median (not pulled by outliers). Text -> most common value."""
    df = df.copy()
    log = []
    for c in df.columns[df.isna().any()].drop(list(skip), errors="ignore"):
        n = int(df[c].isna().sum())
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]):
            value = df[c].median()
        else:
            value = df[c].mode().iloc[0] if df[c].notna().any() else "Unknown"
        df[c] = df[c].fillna(value)
        log.append(f"Filled {n} missing values in '{c}' with {value}.")
    return df, log or ["No missing values to fill."]


def outlier_report(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Count outliers with the IQR rule. They are REPORTED, never deleted:
    a user with 50,000 followers is unusual but real."""
    rows = []
    for c in columns:
        q1, q3 = df[c].quantile([0.25, 0.75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        n = int(((df[c] < low) | (df[c] > high)).sum())
        rows.append({"column": c, "lower limit": round(low, 2), "upper limit": round(high, 2),
                     "outliers": n, "outliers %": round(100 * n / len(df), 1),
                     "skewness": round(float(df[c].skew()), 2)})
    return pd.DataFrame(rows).sort_values("outliers %", ascending=False, ignore_index=True)


# ---------------------------------------------------------------------------
# Dataset A: user behaviour
# ---------------------------------------------------------------------------
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create three new columns (feature engineering).

    engagement_score         average percentile of likes, comments and shares (0-1).
                             Percentiles put all three on the same scale, so no
                             single metric dominates. 0.8 = more active than 80%.
    follower_following_ratio followers / (following + 1); +1 avoids dividing by 0.
    activity_intensity       sessions per week x minutes per session.
    """
    df = df.copy()
    sources = config.ENGINEERED["engagement_score"]
    df["engagement_score"] = df[sources].rank(pct=True).mean(axis=1).round(4)
    df["follower_following_ratio"] = (df["followers_count"] / (df["following_count"] + 1)).round(3)
    df["activity_intensity"] = (df["weekly_sessions"] * df["avg_session_duration_minutes"]).round(1)
    return df


def clean_a(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Clean Dataset A. The raw table is never changed; a cleaned copy is returned."""
    log = [f"Started with {len(raw):,} rows."]
    df = strip_spaces(raw)

    before = len(df)
    df = df.drop_duplicates()
    df[config.ID] = df[config.ID].astype(str)
    df = df.drop_duplicates(subset=config.ID).reset_index(drop=True)
    log.append(f"Removed {before - len(df)} duplicate rows / repeated user IDs.")

    df[config.DATE] = pd.to_datetime(df[config.DATE], errors="coerce")
    log.append(f"Converted '{config.DATE}' to a real date.")

    df, fill_log = fill_missing(df, skip=[config.DATE])
    log += fill_log

    df = add_features(df)
    log.append("Added engineered features: " + ", ".join(config.ENGINEERED) + ".")
    log.append(f"Finished with {len(df):,} rows and {df.shape[1]} columns.")
    return df, log


# ---------------------------------------------------------------------------
# Dataset B: sentiment posts
# ---------------------------------------------------------------------------
def parse_hashtags(text) -> list[str]:
    """'#Nature #Park' -> ['nature', 'park']"""
    if not isinstance(text, str):
        return []
    tags = [t.strip("#").lower() for t in text.replace(",", " ").split()]
    return list(dict.fromkeys(t for t in tags if t))  # remove duplicates, keep order


def group_sentiment(label) -> str:
    """Fine-grained emotion ('Joy') -> group ('Positive'). Unknown -> 'Other'."""
    return config.SENTIMENT_GROUPS.get(" ".join(str(label).split()).lower(), "Other")


def clean_b(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Clean Dataset B and add hashtag lists, time parts and sentiment groups."""
    log = [f"Started with {len(raw):,} posts."]
    df = raw.drop(columns=[c for c in raw.columns if str(c).startswith("Unnamed")])
    df = strip_spaces(df)
    log.append("Dropped leftover index columns and trimmed extra spaces in the text.")

    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df["Year"] = df["Timestamp"].dt.year
    df["Month"] = df["Timestamp"].dt.month
    df["Hour"] = df["Timestamp"].dt.hour
    df["Weekday"] = df["Timestamp"].dt.day_name()
    log.append("Parsed timestamps and rebuilt Year / Month / Hour / Weekday from them.")

    for c in ("Likes", "Retweets"):
        df[c] = pd.to_numeric(df[c], errors="coerce")

    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    log.append(f"Removed {before - len(df)} duplicate posts.")

    df["hashtag_list"] = df["Hashtags"].map(parse_hashtags)
    df["sentiment_group"] = df["Sentiment"].map(group_sentiment)
    log.append("Split hashtags into lists and grouped ~190 emotions into 4 sentiment groups.")

    missing = df[["Likes", "Retweets"]].isna().sum().sum()
    df[["Likes", "Retweets"]] = df[["Likes", "Retweets"]].fillna(df[["Likes", "Retweets"]].median())
    log.append(f"Filled {missing} missing like/retweet counts with the median.")
    log.append(f"Finished with {len(df):,} posts.")
    return df, log


def log1p_skewed(df: pd.DataFrame, columns: list[str], threshold: float = 2.0):
    """log(1 + x) for very right-skewed columns (e.g. followers), so a few huge
    accounts do not dominate distance-based methods. Returns (df, changed columns)."""
    df = df.copy()
    changed = [c for c in columns if df[c].min() >= 0 and df[c].skew() > threshold]
    df[changed] = np.log1p(df[changed])
    return df, changed
