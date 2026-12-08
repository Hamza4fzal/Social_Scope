"""Prediction with Decision Tree, KNN and Naive Bayes, always compared with baselines.

Three integrity rules live here:
  1. No data leakage: the target and every column it is built from are removed
     from the inputs (and the reason for each removal is shown).
  2. Every model is compared with two "dummy" baselines that just guess.
  3. Scaling / encoding sit inside a Pipeline, so they learn from training data only.
"""

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text

import config

BASELINES = ["Baseline: most common class", "Baseline: random guess"]

# What can be predicted, and how each target is defined.
TARGETS = {
    "Engagement level (High / Low)": "High if the engagement score is above the median, otherwise Low.",
    "Engagement level (Low / Medium / High)": "The engagement score cut into thirds of users.",
    "Platform satisfaction (3 classes)": "Dissatisfied / Neutral / Satisfied (five answers merged into three).",
    "Productivity impact": "Decreased / No Change / Increased, predicted directly.",
    "Primary platform": "Which platform the user mainly uses (15 classes).",
    "Preferred content type": "Which kind of content the user prefers (12 classes).",
}
_DIRECT = {"Productivity impact": "productivity_impact", "Primary platform": "primary_platform",
           "Preferred content type": "preferred_content_type"}


def make_target(df: pd.DataFrame, target: str) -> tuple[pd.Series, dict[str, str]]:
    """Build the label column, and list the columns that would LEAK the answer."""
    if target.startswith("Engagement"):
        score = df["engagement_score"]
        if "High / Low" in target:
            y = pd.Series(np.where(score > score.median(), "High", "Low"), index=df.index)
        else:
            y = pd.qcut(score, 3, labels=["Low", "Medium", "High"]).astype(str)
        leaks = {"engagement_score": "the target is built from it"}
        leaks |= {c: "used to calculate the target" for c in config.ENGINEERED["engagement_score"]}
        leaks["engagement_rate_pct"] = "almost the same thing as engagement (proxy)"
    elif target.startswith("Platform satisfaction"):
        col = "platform_satisfaction"
        y = df[col].map(config.SATISFACTION_3).fillna(df[col])
        leaks = {col: "this is the target"}
    else:
        col = _DIRECT[target]
        y = df[col].astype(str)
        leaks = {col: "this is the target"}
    return y.rename("target"), leaks


def select_features(leaks: dict[str, str]) -> tuple[list[str], list[str], pd.DataFrame]:
    """Inputs = behaviour + demographics, minus everything that must not be used.
    Returns (numeric inputs, categorical inputs, table of excluded columns + reason)."""
    excluded = dict(leaks)
    for feature, sources in config.ENGINEERED.items():  # derived columns leak too
        if feature not in excluded and set(sources) & set(leaks):
            excluded[feature] = "built from a target column (leakage)"
    excluded[config.ID] = "an ID says nothing about behaviour"
    excluded[config.DATE] = "raw date (account_age_years already covers it)"
    for c in config.SENSITIVE:
        excluded[c] = "sensitive health field (ethics rule)"
    for c in config.OUTCOMES:
        excluded.setdefault(c, "another outcome, not a behaviour")

    numeric = [c for c in config.CLUSTER_FEATURES + config.EXTRA_NUMERIC + ["age"]
               + list(config.ENGINEERED) if c not in excluded]
    categorical = [c for c in config.CATEGORICAL + config.DEMOGRAPHICS
                   if c != "age" and c not in excluded]
    table = pd.DataFrame(excluded.items(), columns=["column", "why it is excluded"])
    return numeric, categorical, table


def _prep(numeric, categorical, scale=True) -> ColumnTransformer:
    """Scale numbers, one-hot encode categories (e.g. platform -> 15 yes/no columns)."""
    return ColumnTransformer([
        ("num", StandardScaler() if scale else "passthrough", numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])


def build_models(numeric, categorical, max_depth=5, n_neighbors=15) -> dict[str, Pipeline]:
    """Two baselines + the three real models, each as preprocessing -> classifier."""
    rs = config.RANDOM_STATE
    return {
        BASELINES[0]: Pipeline([("prep", _prep(numeric, categorical)),
                                ("clf", DummyClassifier(strategy="most_frequent"))]),
        BASELINES[1]: Pipeline([("prep", _prep(numeric, categorical)),
                                ("clf", DummyClassifier(strategy="stratified", random_state=rs))]),
        # A tree compares one feature with a threshold, so it needs no scaling.
        "Decision Tree": Pipeline([("prep", _prep(numeric, categorical, scale=False)),
                                   ("clf", DecisionTreeClassifier(max_depth=max_depth,
                                                                  min_samples_leaf=20, random_state=rs))]),
        # KNN uses distances, so scaling is essential.
        "KNN": Pipeline([("prep", _prep(numeric, categorical)),
                         ("clf", KNeighborsClassifier(n_neighbors=n_neighbors))]),
        "Naive Bayes": Pipeline([("prep", _prep(numeric, categorical)), ("clf", GaussianNB())]),
    }


def train_and_evaluate(X: pd.DataFrame, y: pd.Series, models: dict, test_size=0.2) -> dict:
    """80/20 stratified split + 5-fold cross-validation on the training part.
    'Stratified' keeps the class proportions the same in every part."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=config.RANDOM_STATE)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    classes = sorted(y.unique())

    rows, details = [], {}
    for name, model in models.items():
        cv = cross_validate(model, X_train, y_train, cv=folds, scoring="f1_macro")
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        # "macro" = every class counts equally, so guessing the big class can't look good.
        rows.append({
            "model": name,
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "precision": round(precision_score(y_test, pred, average="macro", zero_division=0), 4),
            "recall": round(recall_score(y_test, pred, average="macro", zero_division=0), 4),
            "f1": round(f1_score(y_test, pred, average="macro", zero_division=0), 4),
            "cv f1 (mean ± sd)": f"{cv['test_score'].mean():.3f} ± {cv['test_score'].std():.3f}",
        })
        details[name] = {
            "confusion": pd.DataFrame(confusion_matrix(y_test, pred, labels=classes),
                                      index=classes, columns=classes),
            "report": pd.DataFrame(classification_report(y_test, pred, labels=classes,
                                                         output_dict=True, zero_division=0)).T.round(3),
        }
    return {"comparison": pd.DataFrame(rows), "models": models, "details": details,
            "n_train": len(X_train), "n_test": len(X_test)}


def honesty_check(comparison: pd.DataFrame) -> dict:
    """Does the best real model actually beat guessing? (compares macro-F1)"""
    is_base = comparison["model"].isin(BASELINES)
    best = comparison[~is_base].loc[comparison[~is_base]["f1"].idxmax()]
    gain = best["f1"] - comparison[is_base]["f1"].max()
    if gain < 0.02:
        level, msg = "none", (
            f"The best model ({best['model']}) is no better than guessing (F1 gain {gain:+.3f}). "
            "The inputs carry little or no signal for this target. That is a valid finding, "
            "not a bug, and is common in synthetic data.")
    elif gain < 0.05:
        level, msg = "weak", (f"{best['model']} beats the baselines only slightly "
                              f"(F1 gain {gain:+.3f}). Treat the results with caution.")
    else:
        level, msg = "ok", f"{best['model']} clearly beats the baselines (F1 gain {gain:+.3f})."
    return {"best": best["model"], "gain": gain, "level": level, "message": msg}


def _feature_names(model: Pipeline) -> list[str]:
    return [n.split("__", 1)[1] for n in model.named_steps["prep"].get_feature_names_out()]


def tree_importances(tree: Pipeline, top: int = 12) -> pd.DataFrame:
    """Which inputs the Decision Tree used most (sums to 1)."""
    imp = pd.Series(tree.named_steps["clf"].feature_importances_, index=_feature_names(tree))
    imp = imp[imp > 0].nlargest(top)
    return imp.rename_axis("feature").reset_index(name="importance")


def tree_rules(tree: Pipeline, depth: int = 3) -> str:
    """The top of the tree as if/else text."""
    return export_text(tree.named_steps["clf"], feature_names=_feature_names(tree), max_depth=depth)


def predict_one(model: Pipeline, values: dict) -> tuple[str, pd.Series]:
    """Predict one made-up user; also return the probability of each class."""
    X = pd.DataFrame([values])
    proba = pd.Series(model.predict_proba(X)[0], index=model.classes_).sort_values(ascending=False)
    return str(model.predict(X)[0]), proba


def save_models(models: dict, target: str) -> list[str]:
    """Save the three real models as .joblib files."""
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    slug = "".join(ch if ch.isalnum() else "_" for ch in target.lower()).strip("_")
    names = []
    for name, model in models.items():
        if name not in BASELINES:
            path = config.MODELS_DIR / f"{slug}__{name.lower().replace(' ', '_')}.joblib"
            joblib.dump(model, path)
            names.append(path.name)
    return names
