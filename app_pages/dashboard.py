"""Dashboard: headline numbers and charts for both datasets, plus the latest results."""

import streamlit as st

from modules import temporal_analysis as ta
from modules import sentiment_analysis as sa
from modules import user_analysis as ua
from utils import charts, ui

ui.hero("Dashboard", "The big picture of both datasets at a glance, plus the latest "
        "results from the analysis pages.", eyebrow="Overview")
ss = st.session_state

# ---- Dataset A ----------------------------------------------------------------
a = ui.data_a()
ui.section("👥 Dataset A · User behaviour")
if a is None:
    st.warning("Dataset A is not available. See Dataset Management.")
else:
    ui.kpis(ua.kpis(a))
    left, right = st.columns(2)
    with left:
        counts = a["primary_platform"].value_counts().rename_axis("platform").reset_index(name="users")
        ui.plot(charts.bar(counts, "platform", "users", "Users by main platform",
                           horizontal=True, y_label="Users", height=430))
    with right:
        ui.plot(charts.histogram(a, "daily_screen_time_minutes", "Daily screen time", height=430))
    ages = ua.group_summary(a, "age_group", "engagement_score").sort_values("age_group")
    ui.plot(charts.bar(ages, "age_group", "mean", "Average engagement score by age group",
                       x_label="Age group", y_label="Engagement score (0–1)", labels=True, height=330))
    ui.explain("Engagement score = average percentile of likes, comments and shares. "
               "0.5 is a typical user; bars at almost the same height mean age makes little difference.")

# ---- Dataset B ----------------------------------------------------------------
b = ui.data_b()
ui.section("💬 Dataset B · Sentiment posts")
if b is None:
    st.warning("Dataset B is not available. See Dataset Management.")
else:
    ui.kpis({
        "Posts": f"{len(b):,}",
        "Different users": f"{b['User'].nunique():,}",
        "Emotion labels": b["Sentiment"].nunique(),
        "Positive posts": f"{(b['sentiment_group'] == 'Positive').mean():.0%}",
    })
    left, right = st.columns(2)
    with left:
        share = sa.share_by(b, "Platform")
        ui.plot(charts.stacked_share(share, "Sentiment mix per platform", "Platform",
                                     charts.sentiment_colors(share.columns)))
    with right:
        ui.plot(charts.bar(ta.posts_per(b, "Year"), "Year", "posts", "Posts per year", y_label="Posts"))
    ui.explain("Left: each bar is 100% of one platform's posts. Right: most posts are from 2023, "
               "so comparisons between years are unbalanced.")

# ---- Latest results -------------------------------------------------------------
ui.section("Latest analysis results", "Filled in once you run the analysis pages.")
c1, c2, c3 = st.columns(3)
with c1.container(border=True, key="card_res_seg"):
    st.markdown("##### 🧩 Segments (K-Means)")
    seg = ss.get("last_segmentation")
    if seg:
        st.markdown(f"k = **{seg['k']}** · silhouette **{seg['silhouette']:.3f}**")
        for name, share in zip(seg["profile"]["segment"], seg["profile"]["share %"]):
            st.markdown(f"- {name}: {share}%")
    else:
        st.page_link("app_pages/audience.py", label="Run in Audience Analysis", icon=":material/arrow_forward:")
with c2.container(border=True, key="card_res_pred"):
    st.markdown("##### 🎯 Prediction")
    pred = ss.get("last_prediction")
    if pred:
        st.markdown(f"Target: **{pred['target']}**  \nBest model: **{pred['honesty']['best']}**")
        st.caption(pred["honesty"]["message"])
    else:
        st.page_link("app_pages/prediction.py", label="Run in Engagement Prediction", icon=":material/arrow_forward:")
with c3.container(border=True, key="card_res_rules"):
    st.markdown("##### 🔗 Association rules")
    rules = ss.get("last_rules")
    if rules is not None:
        st.markdown(f"**{len(rules)}** rules" + (f" · best lift **{rules['lift'].max():.3f}**" if len(rules) else ""))
        if len(rules):
            st.caption(rules.iloc[0]["rule"])
    else:
        st.page_link("app_pages/rules.py", label="Run in Association Rules", icon=":material/arrow_forward:")
