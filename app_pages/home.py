"""Home: what SocialScope is, how it works, and where to go."""

import streamlit as st

import config
from utils import ui

a, b = ui.data_a(), ui.data_b()
ui.hero(
    "SocialScope",
    "Data mining on social media behaviour and sentiment. We find user segments, "
    "hidden patterns and predictors in 25,000 user profiles and ~700 posts, and we "
    "are honest about what the data can and cannot show.",
    eyebrow="Data Mining project",
    chips=[f"{len(a):,} users" if a is not None else "Dataset A missing",
           f"{len(b):,} posts" if b is not None else "Dataset B missing",
           "Clustering · Rules · Classification · Statistics · Sentiment"],
)

# ---- The pipeline in five steps ---------------------------------------------
ui.section("How it works", "Every analysis follows the same five steps.")
steps = [
    ("Load & clean", "Read the CSVs, remove duplicates, fill gaps, add new features."),
    ("Explore", "Profiles, distributions, correlations and hypothesis tests."),
    ("Find patterns", "K-Means segments and association rules (Apriori)."),
    ("Predict", "Decision Tree, KNN and Naive Bayes vs. simple baselines."),
    ("Report", "Export the findings, always with their limitations."),
]
st.markdown(
    "<div class='ss-steps'>" + "".join(
        f"<div class='ss-step'><div class='n'>{i}</div><div class='h'>{h}</div><div class='d'>{d}</div></div>"
        for i, (h, d) in enumerate(steps, 1)) + "</div>",
    unsafe_allow_html=True,
)

# ---- The two datasets -------------------------------------------------------
ui.section("The two datasets", config.NO_MERGE_NOTE)
left, right = st.columns(2)
with left.container(border=True, key="card_data_a"):
    st.markdown("#### 👥 Dataset A · User behaviour")
    st.markdown(ui.tags(("main dataset", "a"), ("one row per user", "m")), unsafe_allow_html=True)
    st.write("Demographics, platform use, screen time, likes, followers, and self-reported "
             "satisfaction and wellbeing for each user.")
    if a is not None:
        c1, c2 = st.columns(2)
        c1.metric("Users", f"{len(a):,}")
        c2.metric("Columns", a.shape[1])
with right.container(border=True, key="card_data_b"):
    st.markdown("#### 💬 Dataset B · Sentiment posts")
    st.markdown(ui.tags(("supporting dataset", "b"), ("one row per post", "m")), unsafe_allow_html=True)
    st.write("Short posts with text, an emotion label, platform, hashtags, likes, "
             "retweets, country and timestamp (2010–2023).")
    if b is not None:
        c1, c2 = st.columns(2)
        c1.metric("Posts", f"{len(b):,}")
        c2.metric("Emotion labels", b["Sentiment"].nunique())

# ---- Page guide ---------------------------------------------------------------
ui.section("What each page does", "Click a page name to open it.")
pages = [
    ("app_pages/dashboard.py", "Dashboard", "Headline numbers and charts for both datasets.", [("A + B", "m")]),
    ("app_pages/data.py", "Dataset Management", "Upload, check and clean the data.", [("A + B", "m")]),
    ("app_pages/individual.py", "Individual Analysis", "One user vs everyone: percentiles, radar, similar users.", [("A", "a")]),
    ("app_pages/audience.py", "Audience Analysis", "Filters, statistics, tests and K-Means segments.", [("A", "a")]),
    ("app_pages/rules.py", "Association Rules", "Apriori: which traits appear together?", [("A", "a"), ("B", "b")]),
    ("app_pages/prediction.py", "Engagement Prediction", "Decision Tree, KNN, Naive Bayes vs baselines.", [("A", "a")]),
    ("app_pages/sentiment.py", "Sentiment & Time", "Emotions, hashtags, posting times and text.", [("B", "b")]),
    ("app_pages/reports.py", "Reports", "Download an HTML / Markdown / CSV report.", [("A + B", "m")]),
    ("app_pages/about.py", "About & Methods", "Every technique explained in plain words.", [("Guide", "m")]),
]
for i, (path, title, text, tag_list) in enumerate(pages):
    if i % 3 == 0:
        columns = st.columns(3)  # a new row of three cards
    with columns[i % 3].container(border=True, key=f"card_page_{i}", height="stretch"):
        st.page_link(path, label=f"**{title}**", icon=":material/arrow_forward:")
        st.caption(text)
        st.markdown(ui.tags(*tag_list), unsafe_allow_html=True)

st.caption("⚠️ " + config.PROVENANCE_NOTE)
