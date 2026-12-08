"""Reports: export the findings as HTML, Markdown and CSV."""

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

import config
from modules import association_rules as ar
from modules import classification as clf
from modules import report_generator as rg
from modules import sentiment_analysis as sa
from modules import temporal_analysis as ta
from utils import charts, ui

ui.hero("Reports", "Download your findings as one HTML file (with charts), a Markdown summary and CSV "
        "tables. Results you already ran are reused; anything missing is computed with default "
        "settings. Every report ends with the data limitations.", eyebrow="Results")
ss = st.session_state
a, b = ui.data_a(), ui.data_b()

st.markdown("**Include these sections**")
choices = {name: st.checkbox(name, value=True) for name in
           ["Dataset summary", "Segments (K-Means)", "Association rules", "Model comparison", "Sentiment & time"]}


def default_prediction() -> dict:
    """Engagement High/Low on 10,000 users with default settings."""
    target = "Engagement level (High / Low)"
    y, leaks = clf.make_target(a, target)
    numeric, categorical, _ = clf.select_features(leaks)
    X, _, y, _ = train_test_split(a[numeric + categorical], y, train_size=min(10_000, len(a) - 1),
                                  stratify=y, random_state=config.RANDOM_STATE)
    result = clf.train_and_evaluate(X, y, clf.build_models(numeric, categorical))
    return {"target": target, "result": result, "honesty": clf.honesty_check(result["comparison"])}


def build() -> tuple[list[rg.Section], dict[str, pd.DataFrame]]:
    sections, csvs = [], {}

    if choices["Dataset summary"]:
        s = rg.Section("Dataset summary", [config.NO_MERGE_NOTE])
        rows = []
        if a is not None:
            rows.append({"dataset": "A · user behaviour", "rows": len(a), "columns": a.shape[1], "one row per": "user"})
            s.text.append("Dataset A cleaning: " + " ".join(ui.cleaning_log("a")))
        if b is not None:
            rows.append({"dataset": "B · sentiment posts", "rows": len(b), "columns": b.shape[1], "one row per": "post"})
            s.text.append("Dataset B cleaning: " + " ".join(ui.cleaning_log("b")))
        s.tables.append(("Datasets", pd.DataFrame(rows)))
        sections.append(s)

    if choices["Segments (K-Means)"] and a is not None:
        seg = ui.segmentation()
        s = rg.Section(f"Segments (K-Means, k = {seg['k']})", [
            f"K-Means on {len(seg['features'])} standardised behaviour features. Silhouette = "
            f"{seg['silhouette']:.3f} (on a {config.SILHOUETTE_SAMPLE:,}-user sample). Segment names come "
            "from each segment's z-scores compared with the average user."])
        s.tables += [("Segment profiles (averages)", seg["profile"]),
                     ("Why each segment got its name", seg["names"].reset_index())]
        pos = a.sample(min(3000, len(a)), random_state=config.RANDOM_STATE).index
        idx = a.index.get_indexer(pos)
        points = pd.DataFrame(seg["pca_coords"][idx, :2], columns=["PC1", "PC2"]).assign(
            segment=seg["segment"].iloc[idx].to_numpy())
        s.charts.append(("PCA view of the segments (3,000 users)", charts.scatter(
            points, "PC1", "PC2", "Segments on the first two principal components", color="segment",
            colors=charts.colors_for(points["segment"]), size=5, opacity=0.6)))
        sections.append(s)
        csvs["segments.csv"] = pd.DataFrame({config.ID: a[config.ID], "segment": seg["segment"]})

    if choices["Association rules"] and a is not None:
        rules = ss.get("last_rules")
        if rules is None:
            rules = ar.mine_rules(ar.build_basket(a, config.RULES_NUMERIC, config.RULES_CATEGORICAL))
        s = rg.Section("Association rules", [f"{len(rules)} rules with lift above 1. "
                                             "Rules show co-occurrence, not causation."])
        if warning := ar.weak_lift_warning(rules):
            s.text.append(warning)
        if len(rules):
            s.tables.append(("Top 15 rules by lift", rules.head(15)[["rule", "support", "confidence", "lift"]]))
            s.charts.append(("Support vs confidence", charts.scatter(
                rules, "support", "confidence", "Every rule (colour = lift)", color="lift",
                continuous=True, hover=["rule"], size=9)))
            csvs["association_rules.csv"] = rules
        sections.append(s)

    if choices["Model comparison"] and a is not None:
        if "result" not in ss.get("last_prediction", {}):
            ss["last_prediction"] = default_prediction()
        pred = ss["last_prediction"]
        comparison = pred["result"]["comparison"]
        s = rg.Section(f"Model comparison: {pred['target']}", [
            f"Trained on {pred['result']['n_train']:,} rows and tested on {pred['result']['n_test']:,} unseen "
            "rows after the leakage check, with 5-fold cross-validation.", pred["honesty"]["message"]])
        s.tables.append(("Test-set scores (macro-averaged)", comparison))
        s.charts.append(("Model scores", charts.model_scores(comparison)))
        sections.append(s)
        csvs["model_scores.csv"] = comparison

    if choices["Sentiment & time"] and b is not None:
        busy = ta.busiest(b)
        groups = b["sentiment_group"].value_counts(normalize=True).mul(100).round(1)
        s = rg.Section("Sentiment & time (Dataset B)", [
            f"{b['Sentiment'].nunique()} emotion labels were grouped into four groups: "
            + ", ".join(f"{g} {groups.get(g, 0)}%" for g in config.GROUP_ORDER) + ".",
            f"Busiest hour {busy['Busiest hour']}, busiest weekday {busy['Busiest weekday']}, "
            f"busiest year {busy['Busiest year']} (posts span {busy['Date range']}).",
            config.TIMESTAMP_NOTE])
        share = sa.share_by(b, "Platform")
        s.charts += [("Sentiment per platform", charts.stacked_share(
                          share, "Sentiment mix per platform", "Platform", charts.sentiment_colors(share.columns))),
                     ("Posts per hour", charts.bar(ta.posts_per(b, "Hour"), "Hour", "posts",
                                                   "Posts per hour of the day", y_label="Posts"))]
        s.tables.append(("Top 10 hashtags", sa.hashtag_table(b).head(10)))
        sections.append(s)
    return sections, csvs


if st.button("Generate report", type="primary", icon=":material/description:"):
    with st.spinner("Building the report (computing anything missing with defaults)…"):
        sections, csvs = build()
        ss["report"] = (rg.build_html(sections), rg.build_markdown(sections), csvs)

if "report" in ss:
    html_report, md_report, csvs = ss["report"]
    st.success("Report ready.", icon=":material/check_circle:")
    c1, c2 = st.columns(2)
    c1.download_button("⬇️ HTML report (with charts)", html_report.encode(), "socialscope_report.html",
                       "text/html", width="stretch")
    c2.download_button("⬇️ Markdown summary", md_report.encode(), "socialscope_report.md",
                       "text/markdown", width="stretch")
    if csvs:
        st.markdown("**CSV tables**")
        for column, (name, frame) in zip(st.columns(len(csvs)), csvs.items()):
            column.download_button(f"⬇️ {name}", frame.to_csv(index=False).encode(), name, "text/csv",
                                   key=f"csv_{name}", width="stretch")
    with st.expander("Preview the Markdown summary"):
        st.markdown(md_report)
