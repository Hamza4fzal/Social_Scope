"""K-Means segmentation of users, with elbow/silhouette, PCA and automatic names.

    12 behaviour columns -> log(1+x) for skewed ones -> StandardScaler
    -> try k = 2..10 (elbow + silhouette) -> K-Means(k) -> PCA for the picture
    -> profile each cluster -> give it a name
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import config
from modules.data_prep import log1p_skewed

# Features are grouped into three "themes" to name the clusters.
THEMES = {
    "usage": ["daily_screen_time_minutes", "weekly_sessions", "avg_session_duration_minutes",
              "video_consumption_daily_minutes"],
    "engagement": ["likes_per_day", "comments_per_day", "shares_per_week", "posts_per_week"],
    "network": ["followers_count", "following_count"],
}


def scale_features(df: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, StandardScaler, list[str]]:
    """Log-transform skewed columns, then standardise (mean 0, SD 1).

    Why scale? K-Means measures distance. Without scaling, followers (thousands)
    would outweigh comments per day (single digits).
    """
    data, logged = log1p_skewed(df[features].astype(float), features)
    scaler = StandardScaler()
    return scaler.fit_transform(data), scaler, logged


def _sample(n: int) -> np.ndarray:
    """Random rows for the silhouette score (it is O(n²), so 25k rows is too slow)."""
    rng = np.random.default_rng(config.RANDOM_STATE)
    return np.arange(n) if n <= config.SILHOUETTE_SAMPLE else rng.choice(n, config.SILHOUETTE_SAMPLE, replace=False)


def evaluate_k(X: np.ndarray, k_values=range(2, 11)) -> pd.DataFrame:
    """Fit K-Means for each k and record:
    inertia    - total squared distance to the centres (always falls; look for the 'elbow')
    silhouette - how well separated the clusters are (-1..1, higher is better)
    """
    rows_ = _sample(len(X))
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE).fit(X)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(X[rows_], km.labels_[rows_])})
    return pd.DataFrame(rows)


def best_k(scores: pd.DataFrame) -> int:
    """The k with the highest silhouette (smaller k wins near-ties: simpler to explain)."""
    top = scores["silhouette"].max()
    return int(scores.loc[scores["silhouette"] >= top - 0.005, "k"].min())


def elbow_k(scores: pd.DataFrame) -> int:
    """The 'bend' of the inertia curve: the point farthest below the straight
    line from the first to the last point (both axes scaled to 0-1)."""
    k = scores["k"].to_numpy(float)
    y = scores["inertia"].to_numpy(float)
    k, y = (k - k.min()) / (k.max() - k.min()), (y - y.min()) / (y.max() - y.min())
    return int(scores["k"].iloc[np.argmax((1 - k) - y)])


def name_segments(df: pd.DataFrame, labels: np.ndarray, features: list[str]) -> pd.DataFrame:
    """Give every cluster a readable name.

    1. z-score = how far the cluster's average is from everyone's average, in SDs.
    2. Average the z-scores inside each theme (usage / engagement / network).
    3. Above +0.25 = 'high', below -0.25 = 'low', else 'mid'.
    4. A small rule table turns the three levels into a name.
    """
    z = (df[features].groupby(labels).mean() - df[features].mean()) / df[features].std()
    rows = []
    for cluster, zrow in z.iterrows():
        level = {}
        for theme, cols in THEMES.items():
            cols = [c for c in cols if c in features]
            score = zrow[cols].mean() if cols else 0
            level[theme] = "high" if score > 0.25 else "low" if score < -0.25 else "mid"
        top = zrow.abs().nlargest(3).index
        rows.append({
            "cluster": cluster,
            "name": _name_rule(level["usage"], level["engagement"], level["network"]),
            "stands out for": ", ".join(f"{'high' if zrow[f] > 0 else 'low'} {f}" for f in top),
            "usage": level["usage"], "engagement": level["engagement"], "network": level["network"],
        })
    out = pd.DataFrame(rows).set_index("cluster")
    # Two clusters with the same name? Add what makes each one stand out.
    dup = out["name"].duplicated(keep=False)
    out.loc[dup, "name"] = out.loc[dup, "name"] + " (" + out.loc[dup, "stands out for"].str.split(",").str[0] + ")"
    dup = out["name"].duplicated(keep=False)
    out.loc[dup, "name"] = out.loc[dup, "name"] + " #" + out.index[dup].astype(str)
    return out


def _name_rule(usage: str, engagement: str, network: str) -> str:
    if usage == "high" and engagement == "high":
        return "Heavy Engagers"
    if usage == "high":
        return "Passive Scrollers" if engagement == "low" else "Heavy Consumers"
    if engagement == "high":
        return "Active Interactors"
    if network == "high":
        return "Network Builders"
    if usage == "low" and engagement == "low":
        return "Light Users"
    if usage == "low":
        return "Low-Time Users"
    if engagement == "low":
        return "Quiet Observers"
    return "Average Users"


def run_kmeans(df: pd.DataFrame, features: list[str], k: int) -> dict:
    """Full segmentation: scale -> K-Means -> PCA -> profile -> names."""
    X, scaler, logged = scale_features(df, features)
    model = KMeans(n_clusters=k, n_init=10, random_state=config.RANDOM_STATE).fit(X)
    labels = model.labels_
    rows = _sample(len(X))

    # PCA squeezes the features into 3 axes, only so we can DRAW the clusters.
    pca = PCA(n_components=3, random_state=config.RANDOM_STATE)
    coords = pca.fit_transform(X)
    loadings = pd.DataFrame(pca.components_.T, index=features, columns=["PC1", "PC2", "PC3"])

    names = name_segments(df, labels, features)
    profile = df[features].groupby(labels).mean().round(1)
    sizes = pd.Series(labels).value_counts().sort_index()
    profile.insert(0, "share %", (100 * sizes / len(labels)).round(1))
    profile.insert(0, "users", sizes)
    profile.insert(0, "segment", names["name"])

    return {
        "k": k, "features": features, "labels": labels, "X": X, "logged": logged,
        "model": model, "scaler": scaler,
        "silhouette": silhouette_score(X[rows], labels[rows]),
        "names": names, "profile": profile,
        "segment": pd.Series(labels, index=df.index).map(names["name"]),
        "pca_coords": coords, "pca_explained": pca.explained_variance_ratio_, "pca_loadings": loadings,
    }


def save_model(result: dict) -> Path:
    """Save scaler + model + feature list so they can be reused later."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.MODELS_DIR / f"kmeans_k{result['k']}.joblib"
    joblib.dump({k: result[k] for k in ("scaler", "model", "features", "logged")}, path)
    return path
