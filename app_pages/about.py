"""About & Methods: every technique in plain words (what, why, how to read it, limits)."""

import streamlit as st

import config
from utils import ui

ui.hero("About & Methods", "Every technique used in SocialScope, in plain words: what it is, why we "
        "use it, how to read the result, and its limits.", eyebrow="Guide")

METHODS = {
    "🧹 Preparing the data": [
        ("Cleaning & feature engineering",
         "Trim spaces, remove duplicates, turn dates into real dates, fill gaps (median for numbers, "
         "most common value for text). Three new columns: engagement score (average percentile of "
         "likes, comments and shares), follower/following ratio, and activity intensity.",
         "Algorithms need clean, consistent input. Percentiles put metrics with different units on one 0–1 scale.",
         "Dataset Management shows the cleaning log, the outliers and how each column is used.",
         "Outliers are kept (they are real users), so very skewed columns are log-transformed before clustering."),
    ],
    "🧩 Finding groups and patterns": [
        ("K-Means clustering",
         "Splits users into k groups so that each user is closest to its own group's centre.",
         "Fast on 25,000 users, and each centre becomes an easy-to-read segment profile.",
         "Segment table (averages) and names such as 'Heavy Engagers' (usage and engagement both "
         "above average).",
         "Always returns k groups, even if the data has no real clusters, so check the silhouette."),
        ("Choosing k: elbow & silhouette",
         "Elbow: inertia (distance to the centres) for each k; look for the bend. Silhouette: how much "
         "closer users are to their own group than to the next one (−1 to 1).",
         "Two standard, complementary ways to choose the number of segments.",
         "Silhouette near 1 = well separated, near 0 = overlapping. Below 0.25 = weak structure.",
         "The elbow is often unclear; the silhouette is computed on a 5,000-user sample for speed."),
        ("PCA (principal component analysis)",
         "Rotates the data onto new axes that keep as much variation as possible.",
         "Lets us draw 12-dimensional segments on a 2D or 3D chart.",
         "The % of variation says how much of the picture is kept; the top features say what each axis means.",
         "Only for drawing: overlapping colours may still be separate in the full data."),
        ("Association rules (Apriori / FP-Growth)",
         "Finds traits that often appear together and writes them as rules A → B.",
         "Classic market-basket analysis, applied to user profiles (and to hashtags in Dataset B).",
         "Support = how common, confidence = how reliable, lift = how much more than chance (1 = no link).",
         "Rules show co-occurrence, not causes. Numbers are cut into Low/Medium/High, which loses detail."),
    ],
    "🎯 Predicting": [
        ("Decision Tree",
         "Learns a series of yes/no questions about single features that best split the classes.",
         "The easiest model to explain: we can show its rules and what it relies on.",
         "Feature-importance chart and the top of the tree as if/else rules.",
         "Deep trees memorise the training data (we cap the depth)."),
        ("K-Nearest Neighbours (KNN)",
         "Predicts the most common class among the k most similar training users.",
         "Simple, and captures 'similar users behave alike'.",
         "Same scores as the other models.",
         "Needs scaled data; slow with many rows; weak with many features."),
        ("Naive Bayes",
         "Uses Bayes' theorem, assuming every feature is independent and bell-shaped within each class.",
         "Very fast, gives class probabilities, and contrasts well with the other two.",
         "Same scores; also the probability of each class.",
         "Its assumptions are rarely true, especially for yes/no columns."),
        ("Fair evaluation: split, cross-validation, baselines",
         "80/20 stratified train/test split, 5-fold cross-validation, macro-averaged accuracy, precision, "
         "recall and F1, and a confusion matrix.",
         "Every model is compared with two baselines that just guess. If it can't beat them by 0.02 F1, "
         "the app says so.",
         "A model is only useful if it clearly beats the baselines.",
         "Synthetic data may have no learnable signal. That is reported honestly, not hidden."),
        ("Data leakage prevention",
         "Leakage = the model secretly sees the answer (e.g. likes, when engagement is built from likes).",
         "Without it, accuracy looks great but means nothing.",
         "The leakage panel lists every excluded column with its reason.",
         "Only known relationships can be checked."),
    ],
    "📐 Statistics, sentiment and time": [
        ("Hypothesis tests & correlation",
         "Kruskal–Wallis and ANOVA (do groups differ?), chi-square (are two categories related?), "
         "Pearson and Spearman correlation.",
         "Charts show differences; tests say whether they are bigger than chance.",
         "p < 0.05 = probably not chance. Effect size (ε², η², Cramér's V, |r|) = how big it really is.",
         "With 25,000 users, tiny differences become 'significant', so we judge by effect size."),
        ("Sentiment grouping, hashtags & text",
         "~190 emotion labels are grouped into Positive / Negative / Neutral / Other with a dictionary; "
         "hashtags are split and counted; words are counted without common words.",
         "The raw labels are too rare to study one by one.",
         "Shares per platform and country; hashtag popularity and likes.",
         "The grouping is a judgement call; mixed feelings like nostalgia go to 'Other'."),
        ("Time patterns",
         "Posts and engagement by year, month, weekday and hour; a weekday × hour heatmap; sentiment by year.",
         "Shows when people post and whether the mood changes over time.",
         "Busiest periods and trend lines.",
         config.TIMESTAMP_NOTE + " Most posts are from 2023."),
        ("TF-IDF text classifier",
         "Turns each post into word weights (TF-IDF) and trains Naive Bayes and Logistic Regression "
         "to predict the sentiment group.",
         "Shows how strongly the words reveal the mood.",
         "Accuracy and macro-F1 vs a baseline, using 5-fold cross-validation.",
         "Only ~700 short posts, so the result is indicative only."),
    ],
}

for heading, methods in METHODS.items():
    ui.section(heading)
    for title, what, why, read, limits in methods:
        with st.expander(f"**{title}**"):
            c1, c2 = st.columns(2)
            c1.markdown(f"**What it is**  \n{what}")
            c2.markdown(f"**Why we use it**  \n{why}")
            c1.markdown(f"**How to read it**  \n{read}")
            c2.markdown(f"**Limits**  \n{limits}")

ui.section("⚖️ Integrity & ethics rules", "Built into the code, not just promised.")
rules = [
    "Only anonymised rows already in the datasets are analysed: no scraping, APIs or logins.",
    "Mental health, addiction, sleep and cyberbullying are never predicted, never model inputs and never clustered.",
    "No data leakage: excluded columns and the reasons are always shown.",
    "Every model is compared with a baseline; weak results are reported, not hidden.",
    "Datasets A and B are never merged.",
    "Correlation and association are never presented as causation.",
    f"Every random step uses random_state = {config.RANDOM_STATE}, so results are reproducible.",
    "The original files in data/raw/ are never modified.",
]
c1, c2 = st.columns(2)
for i, rule in enumerate(rules):
    (c1 if i % 2 == 0 else c2).markdown(f"✅ {rule}")

ui.section("📚 Data sources and limitations")
st.markdown("- **Dataset A**: social media user behaviour (Kaggle), 25,000 users × 45 columns, one row per user.\n"
            "- **Dataset B**: social media sentiment (Kaggle, `sentimentdataset.csv`), ~730 posts from 2010–2023.")
st.warning(config.PROVENANCE_NOTE)
for line in config.LIMITATIONS:
    st.markdown(f"- {line}")
