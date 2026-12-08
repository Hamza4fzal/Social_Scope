"""Individual Analysis: one anonymised user from the dataset, compared with everyone else."""

import html

import numpy as np
import streamlit as st

import config
from modules import user_analysis as ua
from utils import charts, ui

ui.hero("Individual Analysis", "Pick one anonymised user <b>from the dataset</b> and see how they "
        "compare with everyone else: percentiles, a radar profile, their segment and their 5 most "
        "similar users. No real accounts, scraping or logins.", eyebrow="Analysis · one user")
ss = st.session_state

tab_a, tab_b = st.tabs(["👥 A user profile (Dataset A)", "💬 A poster's posts (Dataset B)"])

with tab_a:
    df = ui.need_a()
    seg = ui.segmentation()
    features = seg["features"]
    ids = df[config.ID].tolist()

    # ---- Choose a user ---------------------------------------------------------
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    if c2.button("🎲 Random user", width="stretch"):
        ss["user_pick"] = ids[np.random.default_rng().integers(len(ids))]
    if ss.get("user_pick") not in ids:
        ss["user_pick"] = ids[0]
    user_id = c1.selectbox("User ID (type to search)", ids, key="user_pick")
    row = ids.index(user_id)
    user = df.iloc[row]
    segment = seg["segment"].iloc[row]

    # ---- Profile card ------------------------------------------------------------
    fields = ["age", "gender", "country", "occupation", "primary_platform",
              "preferred_content_type", "usage_purpose", "primary_device"]
    with st.container(border=True, key="card_profile"):
        st.markdown(f"#### 👤 {user_id} " + ui.tags((f"Segment: {segment}", "m")), unsafe_allow_html=True)
        st.markdown("<div class='ss-profile'>" + "".join(
            f"<div><div class='k'>{f.replace('_', ' ')}</div><div class='v'>{html.escape(str(user[f]))}</div></div>"
            for f in fields) + "</div>", unsafe_allow_html=True)

    pct = ua.user_percentiles(df, user, features)
    st.success(ua.user_summary(pct, segment), icon=":material/auto_awesome:")

    # ---- Percentiles and radar ------------------------------------------------------
    left, right = st.columns(2)
    with left:
        ui.section("Percentile per behaviour")
        ui.table(pct, column_config={"percentile": st.column_config.ProgressColumn(
            "percentile", min_value=0, max_value=100, format="%.0f")}, height=460)
        ui.explain("Percentile 80 means this user's value is higher than 80% of all users.")
    with right:
        ui.section("Radar profile")
        radar = ua.radar_values(df, user, features, seg["segment"] == segment)
        radar = radar.rename(columns={"Segment average": f"Average {segment}"})
        ui.plot(charts.radar(radar, ""))
        ui.explain("Each axis runs from the 1st (centre) to the 99th percentile (edge) of all users.")

    # ---- Similar users ----------------------------------------------------------------
    ui.section("5 most similar users", "Nearest neighbours on the same scaled features used for clustering.")
    idx, dist = ua.similar_users(seg["X"], row)
    rows = [row, *idx]
    similar = df.iloc[rows][[config.ID] + features].copy()
    similar.insert(1, "distance", [0.0, *np.round(dist, 3)])
    similar.insert(2, "segment", seg["segment"].iloc[rows].to_numpy())
    ui.table(similar)
    ui.explain("The first row is the selected user. Smaller distance = more similar behaviour.")

    with st.expander("🔒 Self-reported wellbeing answers (raw values, not a diagnosis)"):
        st.caption("Shown exactly as the user answered. SocialScope never predicts, scores or "
                   "labels mental health or addiction.")
        ui.table(ua.sensitive_values(user))

with tab_b:
    b = ui.need_b()
    counts = b["User"].value_counts()
    st.caption(f"{len(counts):,} users wrote {len(b):,} posts; only {(counts > 1).sum()} wrote more than one.")
    poster = st.selectbox("Poster (most posts first)", counts.index,
                          format_func=lambda u: f"{u} ({counts[u]} {'post' if counts[u] == 1 else 'posts'})")
    posts = b[b["User"] == poster].sort_values("Timestamp", ascending=False)
    ui.table(posts[["Timestamp", "Text", "Sentiment", "sentiment_group", "Platform", "Likes", "Retweets", "Country"]])
    st.info("One or two posts are far too few to infer someone's behaviour. Dataset B supports "
            "post-level analysis, not user profiling.")
    st.caption(config.TIMESTAMP_NOTE)

