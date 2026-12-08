"""Audience Analysis: all users together: distributions, tests, correlations, K-Means segments."""

import pandas as pd
import streamlit as st

import config
from modules import clustering as cl
from modules import user_analysis as ua
from utils import charts, ui

ui.hero("Audience Analysis", "Look at the whole population: how behaviour is distributed, whether "
        "groups really differ (hypothesis tests), what moves together (correlation), and which "
        "natural segments exist (K-Means).", eyebrow="Analysis · all users")
full = ui.need_a()
ss = st.session_state

# ---- Filters (sidebar) ---------------------------------------------------------
st.sidebar.markdown("**Audience filters**")
filters = {col: st.sidebar.multiselect(label, sorted(full[col].astype(str).unique()), key=f"filter_{col}")
           for label, col in config.FILTERS.items()}
df = ua.apply_filters(full, filters)
if any(filters.values()):
    st.info(f"Filtered audience: **{len(df):,}** of {len(full):,} users.", icon=":material/filter_alt:")
if len(df) < 30:
    st.warning("Fewer than 30 users match these filters, which is too few for reliable statistics.")
    st.stop()

ui.kpis(ua.kpis(df))

numeric = config.CLUSTER_FEATURES + ["engagement_score"]
categories = ["primary_platform", "preferred_content_type", "usage_purpose", "primary_device",
              "age_group", "gender", "occupation", "education_level", "income_bracket"]

tabs = st.tabs(["📊 Distributions", "⚖️ Compare groups", "🔗 Correlations", "🧩 Segments (K-Means)", "💡 Insights"])

# ---- 1. Distributions ------------------------------------------------------------
with tabs[0]:
    left, right = st.columns(2)
    with left:
        metric = st.selectbox("Number column", numeric)
        ui.plot(charts.histogram(df, metric, f"Distribution of {metric}"))
        ui.explain("Bar height = how many users fall into each range of values.")
    with right:
        cat = st.selectbox("Category column", categories)
        counts = df[cat].astype(str).value_counts().rename_axis(cat).reset_index(name="users")
        ui.plot(charts.bar(counts, cat, "users", f"Users by {cat}", horizontal=True,
                           y_label="Users", height=max(400, 26 * len(counts) + 110)))

# ---- 2. Compare groups + hypothesis tests -------------------------------------------
with tabs[1]:
    c1, c2 = st.columns(2)
    value = c1.selectbox("Compare this number…", numeric, index=numeric.index("engagement_score"))
    group = c2.selectbox("…across these groups", categories)
    ui.plot(charts.box(df, group, value, f"{value} by {group}"))
    ui.explain("The box covers the middle 50% of users and the line inside is the median. "
               "Groups are sorted by median.")
    ui.table(ua.group_summary(df, group, value))

    ui.section("Is the difference real? (hypothesis tests)",
               "p < 0.05 = unlikely to be chance. The effect size says whether it is big enough to matter.")
    with st.container(border=True, key="card_kw"):
        st.markdown(f"**Kruskal–Wallis**: does *{value}* differ between *{group}* groups? (uses ranks)")
        ui.test_result(ua.kruskal_test(df, group, value))
    with st.container(border=True, key="card_anova"):
        st.markdown("**One-way ANOVA**: the same question, comparing means (assumes normal data)")
        ui.test_result(ua.anova_test(df, group, value))
    with st.container(border=True, key="card_chi"):
        st.markdown("**Chi-square**: are two categories related?")
        c1, c2 = st.columns(2)
        cat_a = c1.selectbox("Category 1", categories, index=0, key="chi_a")
        cat_b = c2.selectbox("Category 2", categories, index=1, key="chi_b")
        if cat_a == cat_b:
            st.info("Choose two different columns.")
        else:
            res = ua.chi_square_test(df, cat_a, cat_b)
            ui.test_result(res)
            with st.expander("Counts table"):
                st.dataframe(res["table"], width="stretch")

# ---- 3. Correlations ------------------------------------------------------------------
with tabs[2]:
    method = st.radio("Method", ["spearman", "pearson"], horizontal=True,
                      help="Spearman uses ranks (robust to skew); Pearson measures straight-line relationships.")
    corr = df[numeric].corr(method=method).round(2)
    ui.plot(charts.heatmap(corr, f"{method.title()} correlation between behaviours", diverging=True, height=680))
    ui.explain("Blue = rise together, red = one rises while the other falls, grey = unrelated (−1 to +1). "
               "Correlation is not causation.")
    left, right = st.columns([1, 1])
    with left:
        ui.section("Strongest pairs")
        ui.table(ua.strongest_pairs(corr))
    with right:
        ui.section("Test one pair")
        x = st.selectbox("X", numeric, index=0)
        y = st.selectbox("Y", numeric, index=numeric.index("likes_per_day"))
        if x != y:
            ui.test_result(ua.correlation_test(df, x, y, method))


# ---- 4. Segmentation (K-Means) ----------------------------------------------------------
def segmentation_tab() -> None:
    st.markdown("K-Means groups users with similar behaviour. It always runs on **all users** "
                "(filters don't change the segments), so every page shares the same segments.")
    source = ui.raw_a()[1]
    with st.form("segment_form"):
        chosen = ss.get("seg_choice", (tuple(config.CLUSTER_FEATURES), None))[0]
        features = st.multiselect("Behaviour features to cluster on", config.CLUSTER_FEATURES, default=list(chosen))
        st.form_submit_button("Find segments", type="primary")
    if len(features) < 3:
        st.warning("Choose at least three features.")
        return

    scores = ui.k_scores(source, tuple(features), full)
    best, elbow = cl.best_k(scores), cl.elbow_k(scores)
    ui.section("Step 1 · Choose k (the number of segments)")
    c1, c2 = st.columns(2)
    with c1:
        ui.plot(charts.k_curve(scores, "inertia", elbow, "Elbow method", "Inertia"))
        ui.explain(f"Inertia always falls as k grows. The bend (the elbow, at k = {elbow}) is where "
                   "extra segments stop helping much.")
    with c2:
        ui.plot(charts.k_curve(scores, "silhouette", best, "Silhouette score", "Silhouette"))
        ui.explain(f"Higher = better separated segments. The best is k = {best} (scored on "
                   f"{config.SILHOUETTE_SAMPLE:,} random users for speed).")
    if scores["silhouette"].max() < 0.25:
        st.warning(f"The best silhouette is only {scores['silhouette'].max():.2f}: the data has weak "
                   "natural clusters. Segments are still a useful summary, but their borders are fuzzy.")
    k = st.slider(f"Number of segments k (silhouette suggests {best}, elbow suggests {elbow})", 2, 10, best,
                  key=f"k_for_{len(features)}_{best}")

    ss["seg_choice"] = (tuple(features), k)
    res = ui.segmentation()
    ss["last_segmentation"] = res
    colors = charts.colors_for(res["names"]["name"])

    ui.section("Step 2 · Meet the segments", "Average of each feature per segment, in original units.")
    ui.kpis({"Segments": res["k"], "Silhouette": f"{res['silhouette']:.3f}",
             "Largest segment": res["profile"].sort_values("users").iloc[-1]["segment"]})
    st.dataframe(res["profile"], width="stretch")
    ui.table(res["names"][["name", "usage", "engagement", "network", "stands out for"]])
    ui.explain("Names come from z-scores: how far each segment's average is above or below everyone's. "
               "'high usage' means more than 0.25 standard deviations above average.")
    if res["logged"]:
        st.caption("Log-transformed before scaling (very skewed): " + ", ".join(res["logged"]))
    if any(filters.values()):
        mix = pd.DataFrame({"filtered audience %": res["segment"].loc[df.index].value_counts(normalize=True) * 100,
                            "all users %": res["segment"].value_counts(normalize=True) * 100}).round(1)
        st.markdown("**Segment mix: filtered audience vs everyone**")
        st.dataframe(mix, width="stretch")

    ui.section("Step 3 · See the segments (PCA)")
    sample = full.sample(min(5000, len(full)), random_state=config.RANDOM_STATE).index
    pos = full.index.get_indexer(sample)
    points = pd.DataFrame(res["pca_coords"][pos], columns=["PC1", "PC2", "PC3"])
    points["segment"] = res["segment"].iloc[pos].to_numpy()
    points["user"] = full[config.ID].iloc[pos].to_numpy()
    explained = res["pca_explained"]
    if st.radio("View", ["2D", "3D"], horizontal=True) == "2D":
        ui.plot(charts.scatter(points, "PC1", "PC2", f"Segments on the first two principal components "
                               f"({explained[:2].sum():.0%} of the variation)", color="segment",
                               colors=colors, hover=["user"], size=5, opacity=0.6, height=540))
    else:
        ui.plot(charts.scatter_3d(points, "PC1", "PC2", "PC3", "segment",
                                  f"Segments in 3D ({explained.sum():.0%} of the variation)", colors))
    ui.explain("Each dot is a user (random 5,000). PCA squeezes all features into 2–3 axes only to draw "
               "them, so overlapping colours do not necessarily mean the segments overlap.")
    loadings = res["pca_loadings"]  # how much each feature contributes to each axis
    for pc, share in zip(loadings.columns, explained):
        top3 = loadings[pc].abs().nlargest(3).index
        st.markdown(f"**{pc}** ({share:.0%} of the variation) is mostly: "
                    + ", ".join(f"{f} ({loadings.loc[f, pc]:+.2f})" for f in top3))

    out = pd.DataFrame({config.ID: full[config.ID], "segment": res["segment"]})
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ Download user → segment CSV", out.to_csv(index=False).encode(),
                       f"segments_k{k}.csv", "text/csv", width="stretch")
    if c2.button("💾 Save model (joblib)", width="stretch"):
        st.success(f"Saved to `{cl.save_model(res).relative_to(config.ROOT)}`")


with tabs[3]:
    segmentation_tab()

# ---- 5. Insights ------------------------------------------------------------------------
with tabs[4]:
    st.markdown("Every group column is tested against every metric. The **five biggest differences** are "
                "shown, ranked by effect size (ε²), because with thousands of users even tiny differences "
                "are 'significant'.")
    with st.spinner("Testing every group × metric pair…"):
        insights = ua.auto_insights(df, categories[:7], ["engagement_score", "daily_screen_time_minutes",
                                    "weekly_sessions", "likes_per_day", "posts_per_week", "followers_count"])
    for i, r in insights.iterrows():
        with st.container(border=True, key=f"card_insight_{i}"):
            st.markdown(f"**{i + 1}. {r['metric']}** differs by **{r['grouped by']}** " +
                        ui.tags((f"{r['effect']} effect", "m"),
                                ("significant" if r["significant"] else "not significant",
                                 "a" if r["significant"] else "b")), unsafe_allow_html=True)
            st.caption(f"Highest: {r['highest']} · Lowest: {r['lowest']} · ε² = {r['ε²']}")
    if (insights["effect"] == "negligible").all():
        st.warning("Even the biggest differences are negligible: behaviour is very similar across all "
                   "groups, which is a sign of synthetic data.")
