"""Individual analysis (one user vs everyone) and audience analysis (statistics).

Why effect sizes? With 25,000 users almost ANY difference gets p < 0.05.
So every test also reports an effect size (how BIG the difference is), and
the plain-English sentence is based on that.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.neighbors import NearestNeighbors

import config

ALPHA = 0.05


# ---------------------------------------------------------------------------
# Individual analysis
# ---------------------------------------------------------------------------
def percentile_of(series: pd.Series, value: float) -> float:
    """Share of users below this value (ties count half), as 0-100."""
    s = series.to_numpy()
    return float(100 * ((s < value).mean() + 0.5 * (s == value).mean()))


def describe_level(pct: float) -> str:
    """Percentile -> words."""
    if pct >= 90:
        return "much higher than most users"
    if pct >= 65:
        return "higher than average"
    if pct > 35:
        return "about average"
    if pct > 10:
        return "lower than average"
    return "much lower than most users"


def user_percentiles(df: pd.DataFrame, user: pd.Series, columns: list[str]) -> pd.DataFrame:
    """One row per metric: the user's value, the average, and the user's percentile."""
    return pd.DataFrame({
        "metric": columns,
        "user value": [user[c] for c in columns],
        "average": [round(df[c].mean(), 1) for c in columns],
        "percentile": [round(percentile_of(df[c], user[c]), 1) for c in columns],
    })


def radar_values(df: pd.DataFrame, user: pd.Series, columns: list[str], segment_mask) -> pd.DataFrame:
    """Scale the user, the average user and the segment average to 0-1 for a radar chart.
    0 = 1st percentile, 1 = 99th percentile (so one extreme user can't squash the rest)."""
    low, high = df[columns].quantile(0.01), df[columns].quantile(0.99)

    def scale(values):
        return ((values - low) / (high - low).replace(0, 1)).clip(0, 1)

    return pd.DataFrame({
        "This user": scale(user[columns].astype(float)),
        "Average user": scale(df[columns].mean()),
        "Segment average": scale(df.loc[segment_mask, columns].mean()),
    })


def similar_users(X: np.ndarray, row: int, n: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """The n nearest users by Euclidean distance on the SCALED clustering features."""
    nn = NearestNeighbors(n_neighbors=n + 1).fit(X)
    dist, idx = nn.kneighbors(X[row : row + 1])
    keep = idx[0] != row  # drop the user themself
    return idx[0][keep][:n], dist[0][keep][:n]


def user_summary(pct: pd.DataFrame, segment: str) -> str:
    """One auto-generated sentence about the user."""
    p = pct.set_index("metric")["percentile"]
    text = f"This user spends more time on screen than {p['daily_screen_time_minutes']:.0f}% of users"
    extremes = (p - 50).abs().drop("daily_screen_time_minutes").nlargest(2).index
    for m in extremes:
        text += f"; their {m.replace('_', ' ')} is {describe_level(p[m])}"
    return text + f". They belong to the **{segment}** segment."


# ---------------------------------------------------------------------------
# Audience analysis
# ---------------------------------------------------------------------------
def kpis(df: pd.DataFrame) -> dict:
    """Headline numbers for a (filtered) audience."""
    return {
        "Users": f"{len(df):,}",
        "Avg screen time": f"{df['daily_screen_time_minutes'].mean():.0f} min/day",
        "Avg likes": f"{df['likes_per_day'].mean():.1f} /day",
        "Avg engagement": f"{df['engagement_score'].mean():.2f}",
        "Top platform": df["primary_platform"].mode().iloc[0],
    }


def apply_filters(df: pd.DataFrame, filters: dict[str, list]) -> pd.DataFrame:
    """Keep rows that match every chosen filter value ({column: [allowed values]})."""
    for column, allowed in filters.items():
        if allowed:
            df = df[df[column].astype(str).isin(allowed)]
    return df


def group_summary(df: pd.DataFrame, group: str, value: str) -> pd.DataFrame:
    """Count, mean and median of `value` for each group, highest mean first."""
    out = df.groupby(group)[value].agg(users="count", mean="mean", median="median").round(3)
    return out.sort_values("mean", ascending=False).reset_index()


def strongest_pairs(corr: pd.DataFrame, n: int = 6) -> pd.DataFrame:
    """The n most correlated feature pairs (ignoring each feature with itself)."""
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack()
    pairs = upper.reset_index()
    pairs.columns = ["feature 1", "feature 2", "r"]
    return pairs.loc[pairs["r"].abs().sort_values(ascending=False).index].head(n)


# ---------------------------------------------------------------------------
# Hypothesis tests. Each returns the same simple dict, so the page can show
# them all the same way.
# ---------------------------------------------------------------------------
def effect_size_label(value: float, small: float, medium: float, large: float) -> str:
    if value < small:
        return "negligible"
    if value < medium:
        return "small"
    if value < large:
        return "medium"
    return "large"


def _result(test, statistic, p, effect_name, effect, size, question) -> dict:
    if p >= ALPHA:
        verdict = f"No significant {question} (p = {p:.3g}). The data show no real difference."
    elif size == "negligible":
        verdict = (f"Statistically significant {question} (p = {p:.3g}), but the effect is "
                   "negligible: with this many users even tiny differences pass the test.")
    else:
        verdict = f"Significant {question} (p = {p:.3g}) with a {size} effect."
    return {"test": test, "statistic": statistic, "p": p, "effect_name": effect_name,
            "effect": effect, "size": size, "verdict": verdict}


def _groups(df, group, value):
    return [g[value].to_numpy() for _, g in df.groupby(group) if len(g) >= 5]


def kruskal_test(df: pd.DataFrame, group: str, value: str) -> dict:
    """Do the groups differ? Uses ranks, so no 'normal distribution' assumption.
    Effect size epsilon² = H / (n - 1)."""
    groups = _groups(df, group, value)
    h, p = stats.kruskal(*groups)
    eps2 = h / (sum(map(len, groups)) - 1)
    return _result("Kruskal–Wallis", h, p, "ε²", eps2, effect_size_label(eps2, 0.01, 0.06, 0.14),
                   f"difference in {value} between {group} groups")


def anova_test(df: pd.DataFrame, group: str, value: str) -> dict:
    """Same question, comparing means (assumes roughly normal data).
    Effect size eta² = between-group variation / total variation."""
    groups = _groups(df, group, value)
    f, p = stats.f_oneway(*groups)
    everything = np.concatenate(groups)
    between = sum(len(g) * (g.mean() - everything.mean()) ** 2 for g in groups)
    eta2 = between / ((everything - everything.mean()) ** 2).sum()
    return _result("One-way ANOVA", f, p, "η²", eta2, effect_size_label(eta2, 0.01, 0.06, 0.14),
                   f"difference in mean {value} between {group} groups")


def chi_square_test(df: pd.DataFrame, col_a: str, col_b: str) -> dict:
    """Are two categories related? Effect size Cramér's V (0 = unrelated, 1 = identical)."""
    table = pd.crosstab(df[col_a], df[col_b])
    chi2, p, _, _ = stats.chi2_contingency(table)
    v = np.sqrt(chi2 / (table.to_numpy().sum() * (min(table.shape) - 1)))
    res = _result("Chi-square", chi2, p, "Cramér's V", v, effect_size_label(v, 0.1, 0.3, 0.5),
                  f"link between {col_a} and {col_b}")
    res["table"] = table
    return res


def correlation_test(df: pd.DataFrame, x: str, y: str, method: str = "spearman") -> dict:
    """Spearman (ranks, robust to skew) or Pearson (straight-line) correlation."""
    r, p = (stats.spearmanr if method == "spearman" else stats.pearsonr)(df[x], df[y])
    res = _result(f"{method.title()} correlation", r, p, "|r|", abs(r),
                  effect_size_label(abs(r), 0.1, 0.3, 0.5), f"correlation between {x} and {y}")
    res["verdict"] += " Correlation is not causation."
    return res


def auto_insights(df: pd.DataFrame, group_cols: list[str], value_cols: list[str], top: int = 5) -> pd.DataFrame:
    """Test every (group, metric) pair and keep the biggest effects.
    Ranked by effect size, not p-value (see the note at the top of this file)."""
    rows = []
    for g in group_cols:
        for v in value_cols:
            res = kruskal_test(df, g, v)
            means = df.groupby(g)[v].mean()
            rows.append({
                "metric": v, "grouped by": g, "ε²": round(res["effect"], 4), "effect": res["size"],
                "significant": res["p"] < ALPHA,
                "highest": f"{means.idxmax()} ({means.max():.2f})",
                "lowest": f"{means.idxmin()} ({means.min():.2f})",
            })
    return pd.DataFrame(rows).sort_values("ε²", ascending=False).head(top).reset_index(drop=True)


def sensitive_values(user: pd.Series) -> pd.DataFrame:
    """The user's own wellbeing answers, shown as-is (never scored or predicted)."""
    return pd.DataFrame({"field": config.SENSITIVE,
                         "self-reported answer": [str(user[c]) for c in config.SENSITIVE]})
