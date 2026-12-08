"""Engagement Prediction: Decision Tree, KNN and Naive Bayes vs baselines, with a leakage check."""

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

import config
from modules import classification as clf
from utils import charts, ui

ui.hero("Engagement Prediction", "Can we predict a user's engagement level (or satisfaction, platform…) "
        "from their other behaviour? Three classic classifiers are trained and always compared with "
        "baselines that just guess.", eyebrow="Analysis · classification")
df = ui.need_a()
ss = st.session_state

# ---- Step 1: target -------------------------------------------------------------------
ui.section("Step 1 · What do we predict?")
target = st.selectbox("Target", list(clf.TARGETS))
st.caption(clf.TARGETS[target])
y, leaks = clf.make_target(df, target)
numeric, categorical, excluded = clf.select_features(leaks)
inputs = numeric + categorical

# ---- Step 2: leakage check ------------------------------------------------------------
ui.section("Step 2 · Leakage check", "Remove anything that would give the answer away.")
if set(leaks) & set(inputs):  # safety net: should never happen
    st.error(f"Leakage: {set(leaks) & set(inputs)} must not be inputs.")
    st.stop()
st.success(f"Passed: none of the {len(inputs)} inputs is the target, a column used to build it, or a "
           "near-copy of it. Sensitive health fields are never used.", icon=":material/verified_user:")
left, mid, right = st.columns([5, 4, 3])
with left:
    st.markdown("**Excluded columns and why**")
    ui.table(excluded, height=330)
with mid:
    st.markdown(f"**Inputs used ({len(inputs)})**")
    ui.table(pd.DataFrame({"input": inputs, "type": ["number"] * len(numeric) + ["category"] * len(categorical)}),
             height=330)
with right:
    balance = y.value_counts().rename_axis("class").reset_index(name="users")
    ui.plot(charts.bar(balance, "class", "users", "Class balance", horizontal=True, y_label="Users", height=330))

# ---- Step 3: train ----------------------------------------------------------------------
ui.section("Step 3 · Train and compare")
with st.form("train_form"):
    c1, c2, c3, c4 = st.columns(4)
    depth = c1.slider("Decision Tree: max depth", 2, 15, 5)
    neighbours = c2.slider("KNN: k neighbours", 1, 51, 15, 2)
    test_size = c3.slider("Test set share", 0.1, 0.4, 0.2, 0.05)
    sizes = sorted({n for n in (2000, 5000, 10000) if n < len(df)} | {len(df)})
    n_rows = c4.select_slider("Rows used (for speed)", sizes, value=min(10000, len(df)))
    clicked = st.form_submit_button("Train and evaluate", type="primary")


@st.cache_resource(show_spinner="Training 5 models with 5-fold cross-validation…", max_entries=8)
def train(source, target, depth, neighbours, test_size, n_rows, _df):
    """Cached: the same settings are only trained once."""
    y, leaks = clf.make_target(_df, target)
    numeric, categorical, _ = clf.select_features(leaks)
    X = _df[numeric + categorical]
    if n_rows < len(X):  # a stratified sample keeps the class proportions
        X, _, y, _ = train_test_split(X, y, train_size=n_rows, stratify=y, random_state=config.RANDOM_STATE)
    models = clf.build_models(numeric, categorical, depth, neighbours)
    return clf.train_and_evaluate(X, y, models, test_size)


if clicked or ss.get("last_prediction", {}).get("target") == target:
    if clicked or "result" not in ss.get("last_prediction", {}):
        result = train(ui.raw_a()[1], target, depth, neighbours, test_size, n_rows, df)
        ss["last_prediction"] = {"target": target, "result": result,
                                 "honesty": clf.honesty_check(result["comparison"])}
    result, honesty = ss["last_prediction"]["result"], ss["last_prediction"]["honesty"]
    comparison = result["comparison"]

    if honesty["level"] == "ok":
        st.success(honesty["message"])
    else:
        st.warning(honesty["message"])
    st.caption(f"Trained on {result['n_train']:,} rows, tested on {result['n_test']:,} unseen rows "
               f"(stratified split, random_state = {config.RANDOM_STATE}).")
    ui.table(comparison)
    ui.plot(charts.model_scores(comparison))
    ui.explain("A useful model must clearly beat the two baselines on the left. Scores are "
               "<b>macro</b>-averaged: every class counts equally, so always guessing the biggest "
               "class cannot look good.")
    st.download_button("⬇️ Download scores CSV", comparison.to_csv(index=False).encode(), "model_scores.csv")

    # ---- Step 4: look inside -------------------------------------------------------------
    ui.section("Step 4 · Look inside the models")
    real = [m for m in result["models"] if m not in clf.BASELINES]
    chosen = st.selectbox("Model", real, index=real.index(honesty["best"]))
    left, right = st.columns(2)
    with left:
        ui.plot(charts.confusion(result["details"][chosen]["confusion"], f"Confusion matrix · {chosen}"))
        ui.explain("Rows = the real class, columns = the predicted class. The diagonal is correct.")
    with right:
        st.markdown("**Scores per class (test set)**")
        st.dataframe(result["details"][chosen]["report"], width="stretch")

    tree = result["models"]["Decision Tree"]
    importance = clf.tree_importances(tree)
    left, right = st.columns(2)
    with left:
        if importance.empty:
            st.info("The tree found no useful split.")
        else:
            ui.plot(charts.bar(importance, "feature", "importance", "What the Decision Tree used most",
                               horizontal=True, y_label="Importance (sums to 1)",
                               height=max(330, 28 * len(importance) + 110)))
            ui.explain("Shows what the tree relied on, not what causes engagement.")
    with right:
        st.markdown("**The top of the tree as if/else rules**")
        st.code(clf.tree_rules(tree), language="text")

    # ---- Step 5: try it ------------------------------------------------------------------
    with st.expander(f"🔮 Predict a made-up user (uses {honesty['best']})"):
        st.caption("Every field starts at the typical value (median or most common). Change any of them.")
        with st.form("custom_user"):
            values, cols = {}, st.columns(3)
            for i, f in enumerate(inputs):
                if f in numeric:
                    values[f] = cols[i % 3].number_input(f, value=float(df[f].median()))
                else:
                    options = sorted(df[f].unique().tolist(), key=str)
                    values[f] = cols[i % 3].selectbox(f, options, index=options.index(df[f].mode().iloc[0]))
            if st.form_submit_button("Predict"):
                label, proba = clf.predict_one(result["models"][honesty["best"]], values)
                st.success(f"Predicted class: **{label}**")
                st.dataframe(proba.rename("probability").round(3).to_frame(), width="stretch")
                if honesty["level"] != "ok":
                    st.caption("⚠️ This model barely beats guessing, so the prediction is not reliable.")

    if st.button("💾 Save trained models (joblib)"):
        st.success("Saved: " + ", ".join(f"`{n}`" for n in clf.save_models(result["models"], target)))
else:
    st.info("Choose the settings and press **Train and evaluate**.", icon=":material/play_circle:")
