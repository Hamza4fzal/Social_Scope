"""Association Rules: Apriori / FP-Growth: which traits tend to appear together?"""

import pandas as pd
import streamlit as st

import config
from modules import association_rules as ar
from utils import charts, ui

ui.hero("Association Rules", "Market-basket analysis applied to people: each user becomes a "
        "\"basket\" of traits, and Apriori finds rules like <i>“users with A often also have B”</i>.",
        eyebrow="Analysis · pattern mining")

# ---- The three numbers behind every rule -------------------------------------------
c1, c2, c3 = st.columns(3)
for column, (name, question, example) in zip((c1, c2, c3), [
    ("Support", "How common is the pattern?", "Share of ALL users who have A and B together."),
    ("Confidence", "How reliable is the rule?", "Of the users with A, the share who also have B."),
    ("Lift", "Is it more than chance?", "1 = unrelated · above 1 = together more often than chance."),
]):
    with column.container(border=True, key=f"card_metric_{name}"):
        st.markdown(f"##### {name}")
        st.markdown(f"**{question}**")
        st.caption(example)
st.caption("⚠️ A rule shows that things occur together, not that A causes B.")


@st.cache_data(show_spinner="Mining rules…", max_entries=16)
def mine(source, numeric, categorical, support, confidence, lift, algorithm, _df):
    basket = ar.build_basket(_df, list(numeric), list(categorical))
    return ar.mine_rules(basket, support, confidence, lift, algorithm), basket.shape[1]


def short(rule: str) -> str:
    """Shorter rule text for the chart: short column names, the 'then' side on a new line."""
    for column, name in config.SHORT_NAMES.items():
        rule = rule.replace(column, name)
    return rule.replace("  →  ", " →<br>")


def show_rules(rules: pd.DataFrame, n_items: int, key: str) -> None:
    ui.kpis({"Items": n_items, "Rules found": len(rules),
             "Best lift": f"{rules['lift'].max():.2f}" if len(rules) else "—",
             "Best confidence": f"{rules['confidence'].max():.0%}" if len(rules) else "—"})
    if rules.empty:
        st.info("No rules pass these limits. Try a lower minimum support or confidence.")
        return
    if warning := ar.weak_lift_warning(rules):
        st.warning(warning)
    ui.section("Top rules in plain English")
    for _, rule in rules.head(5).iterrows():
        st.markdown(f"- {ar.explain_rule(rule)}")
    left, right = st.columns(2)
    with left:
        ui.plot(charts.scatter(rules, "support", "confidence", "Every rule: support vs confidence",
                               color="lift", continuous=True, hover=["rule"], size=9, height=460), key=f"sc_{key}")
        ui.explain("Top-right = common AND reliable. Darker dots = higher lift.")
    with right:
        top = rules.head(10).assign(rule=lambda t: t["rule"].map(short))
        ui.plot(charts.bar(top, "rule", "lift", "Top 10 rules by lift", horizontal=True,
                           y_label="Lift", height=460), key=f"bar_{key}")
        ui.explain("Lift above 1 means the two sides appear together more often than by chance.")
    with st.expander(f"All {len(rules)} rules"):
        ui.table(rules, height=380)
        st.download_button("⬇️ Download rules CSV", rules.to_csv(index=False).encode(),
                           f"rules_{key}.csv", "text/csv", key=f"dl_{key}")


tab_a, tab_b = st.tabs(["👥 User profiles (Dataset A)", "💬 Hashtags (Dataset B)"])

with tab_a:
    df = ui.need_a()
    numbers = config.CLUSTER_FEATURES + ["engagement_score"]
    cats = ["primary_platform", "preferred_content_type", "usage_purpose", "primary_device",
            "age_group", "gender", "ad_click_frequency", "is_content_creator"]
    with st.form("rules_form"):
        c1, c2 = st.columns(2)
        num_sel = c1.multiselect("Number columns (turned into Low / Medium / High)", numbers,
                                 default=config.RULES_NUMERIC)
        cat_sel = c2.multiselect("Category columns", cats, default=config.RULES_CATEGORICAL)
        c1, c2, c3, c4 = st.columns(4)
        support = c1.slider("Min support", 0.01, 0.30, 0.03, 0.01)
        confidence = c2.slider("Min confidence", 0.05, 0.95, 0.30, 0.05)
        lift = c3.slider("Min lift", 0.5, 3.0, 1.0, 0.05)
        algorithm = c4.selectbox("Algorithm", ["apriori", "fpgrowth"],
                                 help="Both find the same rules; FP-Growth is faster on many items.")
        st.form_submit_button("Mine rules", type="primary")
    if not num_sel and not cat_sel:
        st.warning("Choose at least one column.")
    else:
        rules, n_items = mine(ui.raw_a()[1], tuple(num_sel), tuple(cat_sel), support, confidence,
                              lift, algorithm, df)
        st.session_state["last_rules"] = rules
        show_rules(rules, n_items, "a")

with tab_b:
    b = ui.need_b()
    st.caption("Supporting analysis: each post is a basket of its hashtags, platform and sentiment. "
               "With ~700 posts and mostly unique hashtags, expect few rules with low support.")
    c1, c2, c3 = st.columns(3)
    top_n = c1.slider("Use the N most common hashtags", 10, 100, 40, 5)
    support_b = c2.slider("Min support ", 0.005, 0.10, 0.01, 0.005, format="%.3f")
    confidence_b = c3.slider("Min confidence ", 0.05, 0.95, 0.25, 0.05)
    common = set(b["hashtag_list"].explode().value_counts().head(top_n).index)
    baskets = [[f"#{t}" for t in tags if t in common] + [f"platform={p}", f"sentiment={s}"]
               for tags, p, s in zip(b["hashtag_list"], b["Platform"], b["sentiment_group"])]
    basket = ar.basket_from_lists(baskets)
    show_rules(ar.mine_rules(basket, support_b, confidence_b, 1.0, "fpgrowth"), basket.shape[1], "b")
