"""Tests for the data-mining modules, focused on the project's integrity rules."""

import pandas as pd
import pytest

import config
from modules import association_rules as ar
from modules import classification as clf
from modules import clustering as cl
from modules import data_prep as dp
from modules import report_generator as rg
from modules import sentiment_analysis as sa
from modules import temporal_analysis as ta
from modules import user_analysis as ua


@pytest.fixture(scope="session")
def a() -> pd.DataFrame:
    raw = dp.read_csv(dp.find_file_a()).sample(3000, random_state=config.RANDOM_STATE)
    return dp.clean_a(raw.reset_index(drop=True))[0]


@pytest.fixture(scope="session")
def b() -> pd.DataFrame:
    return dp.clean_b(dp.read_csv(dp.find_file_b()))[0]


# ---- Loading and cleaning -------------------------------------------------------
def test_files_have_all_required_columns():
    assert dp.missing_columns(dp.read_csv(dp.find_file_a()), config.REQUIRED_A) == []
    assert dp.missing_columns(dp.read_csv(dp.find_file_b()), config.REQUIRED_B) == []


def test_missing_columns_are_reported():
    assert dp.missing_columns(pd.DataFrame({"user_id": [1]}), ["user_id", "age"]) == ["age"]


def test_empty_file_gives_friendly_error(tmp_path):
    path = tmp_path / "empty.csv"
    path.write_text("")
    with pytest.raises(dp.DataError):
        dp.read_csv(path)


def test_clean_a(a):
    assert a[config.ID].is_unique
    assert not a.drop(columns=[config.DATE]).isna().any().any()
    assert a["engagement_score"].between(0, 1).all()
    assert set(config.ENGINEERED) <= set(a.columns)


def test_fill_missing_uses_median_and_mode():
    df = pd.DataFrame({"n": [1.0, None, 3.0, 100.0], "c": ["x", "x", None, "y"]})
    out, _ = dp.fill_missing(df)
    assert out.loc[1, "n"] == 3.0 and out.loc[2, "c"] == "x"


def test_clean_b(b):
    assert {"sentiment_group", "hashtag_list", "Hour", "Weekday"} <= set(b.columns)
    assert set(b["sentiment_group"]) <= set(config.GROUP_ORDER)
    assert not b.drop(columns=["hashtag_list"]).duplicated().any()


def test_hashtags_and_sentiment_groups():
    assert dp.parse_hashtags(" #Nature #Park #nature") == ["nature", "park"]
    assert dp.group_sentiment(" Joy ") == "Positive"
    assert dp.group_sentiment("Despair") == "Negative"
    assert dp.group_sentiment("not a real label") == "Other"


# ---- Clustering ----------------------------------------------------------------------
def test_clustering(a):
    X, _, _ = cl.scale_features(a, config.CLUSTER_FEATURES)
    scores = cl.evaluate_k(X, range(2, 5))
    assert 2 <= cl.best_k(scores) <= 4 and 2 <= cl.elbow_k(scores) <= 4
    res = cl.run_kmeans(a, config.CLUSTER_FEATURES, 4)
    assert len(res["labels"]) == len(a) and len(set(res["labels"])) == 4
    assert res["names"]["name"].is_unique
    assert res["profile"]["users"].sum() == len(a)


def test_clustering_never_uses_sensitive_or_demographic_columns():
    assert not set(config.CLUSTER_FEATURES) & set(config.SENSITIVE + config.DEMOGRAPHICS + config.OUTCOMES)


def test_segment_names_follow_the_rules():
    assert cl._name_rule("high", "high", "mid") == "Heavy Engagers"
    assert cl._name_rule("low", "low", "mid") == "Light Users"
    assert cl._name_rule("high", "low", "mid") == "Passive Scrollers"


# ---- Association rules ---------------------------------------------------------------
def test_rules(a):
    basket = ar.build_basket(a, config.RULES_NUMERIC, config.RULES_CATEGORICAL)
    rules = ar.mine_rules(basket, 0.03, 0.3, 1.0)
    assert list(rules.columns) == ["rule", "if", "then", "support", "confidence", "lift"]
    assert (rules["lift"] >= 1).all() and rules["confidence"].between(0.3, 1).all()  # rounded to 4 dp
    fp = ar.mine_rules(basket, 0.03, 0.3, 1.0, algorithm="fpgrowth")
    assert set(rules["rule"]) == set(fp["rule"])  # Apriori and FP-Growth agree


def test_levels_are_thirds():
    levels = ar.to_levels(pd.Series(range(300)))
    assert levels.value_counts().to_dict() == {"Low": 100, "Medium": 100, "High": 100}


# ---- Classification -----------------------------------------------------------------
@pytest.mark.parametrize("target", list(clf.TARGETS))
def test_no_leakage_and_no_sensitive_inputs(a, target):
    _, leaks = clf.make_target(a, target)
    numeric, categorical, _ = clf.select_features(leaks)
    inputs = set(numeric + categorical)
    assert not inputs & set(leaks)
    assert not inputs & set(config.SENSITIVE)
    assert config.ID not in inputs


def test_engagement_target_excludes_its_ingredients(a):
    _, leaks = clf.make_target(a, "Engagement level (High / Low)")
    numeric, _, _ = clf.select_features(leaks)
    for col in ["likes_per_day", "comments_per_day", "shares_per_week", "engagement_rate_pct", "engagement_score"]:
        assert col not in numeric


def test_training_and_honesty_check(a):
    y, leaks = clf.make_target(a, "Engagement level (High / Low)")
    numeric, categorical, _ = clf.select_features(leaks)
    res = clf.train_and_evaluate(a[numeric + categorical], y, clf.build_models(numeric, categorical))
    scores = res["comparison"][["accuracy", "precision", "recall", "f1"]]
    assert ((scores >= 0) & (scores <= 1)).all().all()
    assert clf.honesty_check(res["comparison"])["level"] in {"ok", "weak", "none"}


def test_honesty_check_flags_no_signal():
    comparison = pd.DataFrame({"model": clf.BASELINES + ["Decision Tree", "KNN", "Naive Bayes"],
                               "f1": [0.33, 0.50, 0.505, 0.49, 0.50]})
    assert clf.honesty_check(comparison)["level"] == "none"


# ---- Statistics -------------------------------------------------------------------------
def test_statistical_tests(a):
    for res in [ua.kruskal_test(a, "primary_platform", "engagement_score"),
                ua.anova_test(a, "primary_platform", "engagement_score"),
                ua.chi_square_test(a, "primary_platform", "preferred_content_type"),
                ua.correlation_test(a, "daily_screen_time_minutes", "likes_per_day")]:
        assert 0 <= res["p"] <= 1 and res["effect"] >= 0 and res["verdict"]


def test_percentiles():
    s = pd.Series([1, 2, 3, 4])
    assert ua.percentile_of(s, 10) == 100 and ua.percentile_of(s, 0) == 0


# ---- Sentiment and time ------------------------------------------------------------------
def test_sentiment_tables(b):
    share = sa.share_by(b, "Platform")
    assert (share.sum(axis=1).round() == 100).all()
    assert sa.mapping_table(b["Sentiment"])["posts"].sum() == len(b)
    assert not sa.hashtag_table(b).empty


def test_time_tables(b):
    assert ta.posts_per(b, "Hour")["posts"].sum() == b["Hour"].notna().sum()
    assert len(ta.posts_per(b, "Month")) == 12
    assert ta.weekday_hour_grid(b).shape == (7, 24)


# ---- Reports ----------------------------------------------------------------------------
def test_report_always_has_limitations():
    sections = [rg.Section("Test", ["hello"], [("table", pd.DataFrame({"x": [1]}))])]
    assert "Data limitations" in rg.build_html(sections)
    assert "## Data limitations" in rg.build_markdown(sections)
