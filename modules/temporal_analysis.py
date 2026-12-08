"""When are posts published? Counts by year, month, weekday and hour (Dataset B).

These are POST times from the supporting dataset. They say nothing about
when Dataset A's users are online.
"""

import calendar

import pandas as pd

import config

WEEKDAYS = list(calendar.day_name)  # Monday .. Sunday
MONTHS = list(calendar.month_abbr)[1:]  # Jan .. Dec


def posts_per(df: pd.DataFrame, unit: str) -> pd.DataFrame:
    """Posts per Year / Month / Weekday / Hour. Empty periods are shown as 0,
    because a month with no posts is information too."""
    order = {
        "Year": range(int(df["Year"].min()), int(df["Year"].max()) + 1),
        "Month": range(1, 13),
        "Weekday": WEEKDAYS,
        "Hour": range(24),
    }[unit]
    out = df[unit].value_counts().reindex(list(order), fill_value=0)
    out = out.rename_axis(unit).reset_index(name="posts")
    if unit == "Month":
        out["Month"] = MONTHS
    if unit == "Weekday":
        out["Weekday"] = list(calendar.day_abbr)  # Mon .. Sun fits without rotating
    out[unit] = out[unit].astype(str)
    return out


def weekday_hour_grid(df: pd.DataFrame) -> pd.DataFrame:
    """7 x 24 table of post counts (rows Monday..Sunday, columns hours 0..23)."""
    return pd.crosstab(df["Weekday"], df["Hour"]).reindex(index=WEEKDAYS, columns=range(24), fill_value=0)


def likes_by_hour(df: pd.DataFrame) -> pd.DataFrame:
    """Average likes and retweets of posts published in each hour."""
    out = df.groupby("Hour")[["Likes", "Retweets"]].mean().round(1).reindex(range(24))
    return out.rename_axis("Hour").reset_index()


def sentiment_by_year(df: pd.DataFrame) -> pd.DataFrame:
    """% of each year's posts in each sentiment group (+ post count, to spot tiny years)."""
    share = (100 * pd.crosstab(df["Year"], df["sentiment_group"], normalize="index")).round(1)
    share = share[[g for g in config.GROUP_ORDER if g in share.columns]]
    share.insert(0, "posts", df["Year"].value_counts().sort_index())
    return share.rename_axis("Year").reset_index()


def busiest(df: pd.DataFrame) -> dict:
    """Headline facts for the KPI cards."""
    return {
        "Busiest hour": f"{int(df['Hour'].value_counts().idxmax()):02d}:00",
        "Busiest weekday": df["Weekday"].value_counts().idxmax(),
        "Busiest month": MONTHS[int(df["Month"].value_counts().idxmax()) - 1],
        "Busiest year": str(int(df["Year"].value_counts().idxmax())),
        "Date range": f"{df['Timestamp'].min():%Y} – {df['Timestamp'].max():%Y}",
    }
