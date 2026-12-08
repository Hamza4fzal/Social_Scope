"""Sentiment & Time: emotions, platforms, hashtags, posting times and text of posts (Dataset B)."""

import streamlit as st

import config
from modules import sentiment_analysis as sa
from modules import temporal_analysis as ta
from utils import charts, ui

ui.hero("Sentiment & Time", "What do people feel in their posts, where, with which hashtags, and "
        "when do they post? Dataset B only. " + config.NO_MERGE_NOTE, eyebrow="Analysis · posts")
df = ui.need_b()
group_colors = charts.sentiment_colors(config.GROUP_ORDER)

tabs = st.tabs(["😊 Sentiment", "🌍 Platforms & countries", "#️⃣ Hashtags & engagement", "🕒 Time patterns", "📝 Text"])

# ---- 1. Sentiment ----------------------------------------------------------------------
with tabs[0]:
    groups = df["sentiment_group"].value_counts(normalize=True).mul(100).round(1)
    ui.kpis({g: f"{groups.get(g, 0):.0f}%" for g in config.GROUP_ORDER})
    left, right = st.columns(2)
    with left:
        g = groups.reindex(config.GROUP_ORDER).rename_axis("group").reset_index(name="share")
        ui.plot(charts.bar(g, "group", "share", "Posts per sentiment group", x_label="",
                           y_label="Share of posts (%)", color="group", colors=group_colors, labels=True))
        ui.explain("About 190 emotion labels are grouped into four, using the dictionary in config.py.")
    with right:
        n = st.slider("Show the top N raw emotion labels", 5, 40, 15)
        raw = df["Sentiment"].value_counts().head(n).rename_axis("label").reset_index(name="posts")
        ui.plot(charts.bar(raw, "label", "posts", f"Top {n} raw emotion labels", horizontal=True,
                           y_label="Posts", height=max(400, 24 * n + 110)))
        ui.explain("Most raw labels appear only a few times, which is why we group them.")
    table = sa.mapping_table(df["Sentiment"])
    unmapped = table[~table["in dictionary"]]
    if unmapped.empty:
        st.success(f"All {len(table)} labels are in the grouping dictionary.", icon=":material/check_circle:")
    else:
        st.warning("Not in the dictionary (counted as 'Other'): " + ", ".join(unmapped["label"]))
    with st.expander("Full label → group table"):
        ui.table(table)

# ---- 2. Platforms & countries ------------------------------------------------------------
with tabs[1]:
    left, right = st.columns(2)
    with left:
        share = sa.share_by(df, "Platform")
        ui.plot(charts.stacked_share(share, "Sentiment mix per platform", "Platform", group_colors))
    with right:
        top = st.slider("Countries with the most posts", 3, 15, 6)
        share = sa.share_by(df, "Country", top)
        ui.plot(charts.stacked_share(share, f"Sentiment mix in the top {top} countries", "Country", group_colors))
    ui.explain("Each bar is 100% of that platform's (or country's) posts. Countries with few posts give "
               "unstable percentages.")

# ---- 3. Hashtags & engagement ---------------------------------------------------------------
with tabs[2]:
    tags = sa.hashtag_table(df)
    left, right = st.columns(2)
    with left:
        ui.plot(charts.bar(tags.head(15), "hashtag", "posts", "Top 15 hashtags", horizontal=True,
                           y_label="Posts", height=520))
    with right:
        min_posts = st.slider("Only hashtags with at least N posts", 2, 15, 5)
        liked = tags[tags["posts"] >= min_posts].nlargest(15, "avg_likes")
        ui.plot(charts.bar(liked, "hashtag", "avg_likes", f"Most-liked hashtags (≥ {min_posts} posts)",
                           horizontal=True, y_label="Average likes", height=460))
    ui.explain("A post with three hashtags counts once for each. Rare hashtags are left out of the "
               "likes ranking because an average of one or two posts means little.")

    ui.section("Engagement by platform and sentiment")
    left, right = st.columns(2)
    for holder, column in [(left, "Platform"), (right, "sentiment_group")]:
        with holder:
            eng = sa.engagement_by(df, column)
            ui.plot(charts.grouped_bar(eng, column, ["avg_likes", "avg_retweets"],
                                       f"Average likes and retweets by {column}", "Per post"))
            ui.table(eng)
    r = df["Likes"].corr(df["Retweets"])
    ui.plot(charts.scatter(df, "Likes", "Retweets", f"Likes vs retweets (Pearson r = {r:.2f})",
                           color="sentiment_group", colors=group_colors, hover=["Text"], size=8))
    ui.explain("Each dot is one post. A tight upward line means posts that get likes also get retweets.")

# ---- 4. Time patterns ---------------------------------------------------------------------
with tabs[3]:
    st.info(config.TIMESTAMP_NOTE, icon=":material/schedule:")
    ui.kpis(ta.busiest(df))
    left, right = st.columns(2)
    with left:
        ui.plot(charts.bar(ta.posts_per(df, "Year"), "Year", "posts", "Posts per year", y_label="Posts"))
        ui.plot(charts.bar(ta.posts_per(df, "Weekday"), "Weekday", "posts", "Posts per weekday", y_label="Posts"))
    with right:
        ui.plot(charts.bar(ta.posts_per(df, "Month"), "Month", "posts", "Posts per month (all years)",
                           y_label="Posts"))
        ui.plot(charts.bar(ta.posts_per(df, "Hour"), "Hour", "posts", "Posts per hour of the day",
                           x_label="Hour (0–23)", y_label="Posts"))
    ui.explain("Empty periods are shown as zero. Most posts are from 2023, so years are not comparable.")
    ui.plot(charts.heatmap(ta.weekday_hour_grid(df), "When are posts published? (weekday × hour)",
                           fmt=".0f", x_label="Hour", y_label="", height=360))
    ui.explain("Darker cells = more posts at that weekday and hour.")
    left, right = st.columns(2)
    with left:
        ui.plot(charts.line(ta.likes_by_hour(df), "Hour", ["Likes", "Retweets"],
                            "Average engagement by posting hour", x_label="Hour (0–23)", y_label="Per post"))
        ui.explain("Hours with very few posts give unreliable averages (gaps = no posts).")
    with right:
        by_year = ta.sentiment_by_year(df)
        ui.plot(charts.line(by_year, "Year", [g for g in config.GROUP_ORDER if g in by_year],
                            "Sentiment share by year", y_label="% of the year's posts", colors=group_colors))
        small = by_year.loc[by_year["posts"] < 20, "Year"].astype(str).tolist()
        ui.explain("Share of each year's posts per group." +
                   (f" Years with under 20 posts ({', '.join(small)}) are unreliable." if small else ""))

# ---- 5. Text --------------------------------------------------------------------------------
with tabs[4]:
    left, right = st.columns(2)
    with left:
        lengths = df.assign(words=df["Text"].str.split().str.len())
        ui.plot(charts.histogram(lengths, "words", "Post length (words)", nbins=30).update_yaxes(title="Posts"))
    with right:
        n = st.slider("Top N words", 10, 40, 20)
        ui.plot(charts.bar(sa.top_words(df["Text"], n), "word", "count", f"{n} most common words",
                           horizontal=True, y_label="Times used", height=max(400, 22 * n + 110)))
    ui.explain("Words are lower-cased; words under 3 letters and common words ('the', 'and') are removed.")

    ui.section("Can the text predict the sentiment? (TF-IDF classifier)",
               "Supplementary: only ~700 short posts, so treat the result as indicative.")
    if st.button("Run the text classifier", type="primary"):
        with st.spinner("Cross-validating…"):
            result = sa.tfidf_classifier(df["Text"], df["sentiment_group"])
        ui.table(result)
        gain = result["macro F1"].iloc[1:].max() - result["macro F1"].iloc[0]
        st.markdown(f"Best macro-F1 gain over the baseline: **{gain:+.3f}**. Every post was predicted "
                    "by a model that never saw it (5-fold cross-validation).")
