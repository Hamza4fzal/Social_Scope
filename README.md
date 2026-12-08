# SocialScope

**Data Mining on social media behaviour and sentiment.** A Streamlit application, built as a
university Data Mining semester project. It applies clustering, association rules,
classification, statistical testing and sentiment/temporal analysis to two public social media
datasets, and states clearly what the data can and cannot show.

---

## 1. Overview

SocialScope has two analysis modes:

| Mode | What it does |
|---|---|
| **Individual Analysis** | Pick one *anonymised user from the dataset* and see their profile, percentile ranks, radar chart vs. population and segment, their behavioural segment and their 5 most similar users. No real accounts, scraping, APIs or logins. |
| **Audience Analysis** | Analyse all users: filters, distributions, correlations, hypothesis tests, K-Means segments (elbow, silhouette, PCA) and auto-generated insights. |

Additional pages cover Apriori association rules, engagement prediction (Decision Tree / KNN /
Naive Bayes vs. baselines with a leakage check), sentiment & temporal analysis, report export
and a full methodology page.

Everything runs locally on CSV files. Deep learning, recommender systems and complex NLP are out of scope.

## 2. Datasets

Both files live in `data/raw/` and are **never modified**.

### Dataset A: `social_media_user_behavior.csv` (primary)
25,000 rows × 45 columns, one row per user (a profile snapshot, **not** an event log), no
missing values. Column groups: demographics (age, gender, country, occupation, education,
income, relationship), platform usage (primary platform, number of platforms, device), activity
(screen time, weekly sessions, session duration, video minutes), engagement (posts, likes,
comments, shares, engagement rate), account (followers, following, created date, age, verified,
creator), commerce and privacy habits, and self-reported outcomes (satisfaction, productivity
impact, mental-health effect, addiction level, sleep). The loader accepts either spelling
(`behavior` / `behavoir`) via the glob `social_media_user_*.csv`.

### Dataset B: `sentimentdataset.csv` (supporting)
732 posts × 15 columns: text, fine-grained emotion label (191 distinct labels), timestamp
(2010–2023, mostly 2023), user, platform (Instagram/Twitter/Facebook), hashtags, likes, retweets,
country. 685 distinct users, so most users post only once. It is used for post-level sentiment,
hashtag, engagement and temporal analysis only.

### Limitations (also shown in the app and in every exported report)
- Dataset A has one row per user, so no per-user trends over time can be derived.
- Dataset A has **no interaction timestamps**; `account_created_date` is when an account was
  opened, not when the user is active.
- *Dataset provenance and licence should be confirmed from its Kaggle page; results may not
  represent real-world users.* Very uniform distributions and weak correlations suggest Dataset A
  may be synthetic.
- **The datasets are never merged**: different populations, no shared user key.
- Dataset B is small, and its timestamps describe posts, not the daily routines of Dataset A's users.
- Self-reported fields are subjective; mental-health/addiction fields are treated as sensitive.
- Associations and correlations are not causation.

See `docs/DATA_PROFILE.md` for the full automatically generated profile, and
`docs/SocialScope_Project_Guide.docx` for a detailed explanation of the whole project.

## 3. Install and run

Requires Python 3.10+ (tested on Python 3.12 and 3.14, Windows 11). `requirements.txt` uses version
ranges so pip picks builds that suit your Python; `requirements-lock.txt` pins the exact versions
of the original test setup if you need an identical environment.

```bash
cd SocialScope
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

python scripts/profile_data.py   # optional: regenerate docs/DATA_PROFILE.md
streamlit run app.py             # opens http://localhost:8501
pytest                           # run the test suite
```

No other setup is needed: the default CSVs in `data/raw/` load automatically on first run.

## 4. Folder structure

```
SocialScope/
├── app.py                      Home page + global data loading
├── pages/                      1 Dashboard · 2 Dataset Management · 3 Individual · 4 Audience
│                               5 Association Rules · 6 Engagement Prediction
│                               7 Sentiment & Temporal · 8 Reports · 9 About & Methodology
├── modules/                    ALL Data Mining logic (pure functions, no Streamlit)
│   ├── data_loader.py          file discovery, role detection, column classification
│   ├── preprocessing.py        cleaning, outliers, feature engineering, encoders
│   ├── user_analysis.py        individual + audience stats, hypothesis tests, insights
│   ├── clustering.py           K-Means, elbow/silhouette, PCA, profiling, auto-naming
│   ├── association_rules.py    discretisation, Apriori/FP-Growth, rule formatting
│   ├── classification.py       targets, leakage checks, DT/KNN/NB, baselines, metrics
│   ├── sentiment_analysis.py   emotion grouping, hashtags, text stats, TF-IDF models
│   ├── temporal_analysis.py    year/month/weekday/hour aggregations, gaps
│   └── report_generator.py     HTML / Markdown report builder
├── utils/
│   ├── app_state.py            Streamlit glue: session state, caching, sidebar
│   ├── visualizations.py       reusable Plotly charts with one consistent palette
│   └── validation.py           upload validation + friendly error messages
├── config/column_map.py        role → column mapping, sentiment dictionary, settings, notes
├── data/raw/                   original CSVs (read-only)
├── data/processed/             cleaned CSVs written by the app
├── models/saved_models/        joblib models (saved from the UI)
├── scripts/profile_data.py     Step 0 data profiling → docs/DATA_PROFILE.md
├── tests/                      pytest: module tests + headless page smoke tests
├── docs/DATA_PROFILE.md
└── docs/SocialScope_Project_Guide.docx   detailed project explanation (viva guide)
```

**Architecture rule:** every algorithm lives in `modules/` as functions that take DataFrames and
return DataFrames/dicts/figures, without importing Streamlit. Pages only call modules and render
results, so the algorithms can be tested and explained separately from the UI.

## 5. How the code finds columns

`config/column_map.py` maps **logical roles** (e.g. `screen_time`) to real column names (e.g.
`daily_screen_time_minutes`). `data_loader.detect_roles` tries:

1. the exact default name,
2. a case-insensitive match,
3. fuzzy keyword matching on name tokens (e.g. a column whose tokens start with "screen" and "time").

If a role still isn't found, the features that need it are disabled with a warning. The
Dataset Management page lets you override any mapping. Each Dataset A column is then classified as
`identifier`, `numeric-behaviour`, `categorical-behaviour`, `demographic`, `outcome`,
`sensitive` or `date`, and that class decides how the column may be used.

## 6. Module and algorithm guide

| Technique | Where | How it is used |
|---|---|---|
| Cleaning & feature engineering | `preprocessing.py` | Strip/standardise strings, dedupe, parse dates, impute (median/mode), IQR outlier **report** (no deletion), optional winsorising for clustering. New features: `engagement_score` (mean percentile of likes, comments, shares), `follower_following_ratio`, `activity_intensity`. |
| Descriptive stats & tests | `user_analysis.py` | Percentiles, group comparisons, Pearson/Spearman, **Kruskal–Wallis**, **ANOVA**, **chi-square** with effect sizes (ε², η², Cramér's V) and plain-English interpretation. Insights are ranked by effect size, because with 25k users even tiny differences have p < 0.05. |
| **K-Means** | `clustering.py` | Numeric behaviour features only → optional log1p for skewed features → StandardScaler → k = 2…10 evaluated with **elbow** (inertia) and **silhouette** (5,000-row sample) → final `KMeans(n_init=10, random_state=42)`. |
| **PCA** | `clustering.py` | 2D/3D projection for visualisation, explained variance and top loadings. |
| Cluster naming | `clustering.py` | Per-cluster z-scores averaged into usage / engagement / network themes → rule table (e.g. *Heavy Engagers*, *Passive Scrollers*, *Light Users*). Works for any k; duplicates get their most distinctive feature appended. |
| Nearest neighbours | `user_analysis.py` | 5 most similar users on the same scaled features. |
| **Apriori / FP-Growth** | `association_rules.py` | Numeric → Low/Medium/High tertiles + categorical items → boolean basket → `mlxtend`. Filters on support, confidence, lift (> 1 by default). Warns when the best lift is near 1. |
| **Decision Tree, KNN, Naive Bayes** | `classification.py` | sklearn Pipelines (scaler/one-hot fitted on train only), stratified 80/20 split, 5-fold stratified CV, macro metrics, confusion matrix, **two Dummy baselines**, feature importances, rendered tree, custom prediction. |
| **Leakage prevention** | `classification.py` | Removes the target, its source columns (likes/comments/shares for engagement), proxies (`engagement_rate_pct`), derived features, IDs, dates, other outcomes and sensitive fields, and lists each one with its reason. |
| Sentiment grouping | `sentiment_analysis.py` | 191 labels → Positive/Negative/Neutral/Other via an editable dictionary; unmapped labels are listed. Hashtag, platform, country and engagement breakdowns; word counts. Supplementary TF-IDF + NB/LogReg with cross-validated predictions vs. a baseline. |
| Temporal analysis | `temporal_analysis.py` | Posts and engagement by year/month/weekday/hour, weekday × hour heatmap, sentiment share by year, longest gaps. |

### Integrity rules enforced in code
1. Algorithms run only on suitable input (e.g. clustering uses numeric behaviour columns only).
2. No data leakage; excluded columns and reasons are always shown.
3. Every model is compared with a baseline. If the gain is < 0.02, the app says the features carry little or no predictive signal.
4. Datasets A and B are never merged.
5. Association/correlation is never presented as causation.
6. Mental health, addiction, sleep and cyberbullying are never targets, inputs or clustering features.
7. `random_state = 42` everywhere.
8. `data/raw/` is read-only.

## 7. Tests

`pytest` runs:
- `tests/test_pipeline.py`: column-mapping detection (including fuzzy matching on renamed columns), cleaning (no NaNs, no duplicates, correct dtypes), clustering (k clusters, label count = rows, unique names, naming on known structure), association rules (expected columns, lift ≥ 0, Apriori = FP-Growth), classification (no leakage for every target, sensitive never a target, metrics in 0–1, honesty check), sentiment mapping (every label mapped or reported), temporal aggregations, statistical tests and report limitations.
- `tests/test_app_smoke.py`: every page executed headlessly with `streamlit.testing.v1.AppTest`, plus training a model and generating a report.

## 8. Screenshots

_Add screenshots of the Dashboard, Individual Analysis, Segmentation, Association Rules,
Engagement Prediction and Sentiment pages here._

## 9. Known limitations

- Dataset A looks synthetic: distributions are very regular, correlations between behaviour
  metrics are weak, cluster separation (silhouette) is modest, association rules have lift close
  to 1, and models only modestly beat (or fail to beat) the baselines for some targets. The
  app reports all of this rather than hiding it.
- Engagement level is defined from likes/comments/shares, so predicting it requires removing
  those columns. What remains is a hard, honest prediction task.
- The sentiment grouping dictionary is a judgement call; the full mapping is visible and editable.
- Dataset B's timestamps are skewed to 2023, so year-on-year comparisons are unbalanced.

## 10. Future work

- **Event-log data** (sessions with timestamps) to study real daily routines and per-user trends.
- **Forecasting** of activity or engagement over time (e.g. ARIMA/Prophet) once time series exist.
- **Recommender systems** (content or account recommendations) given interaction data.
- Validated provenance for Dataset A, or replacement with a documented real-world survey.
- Richer NLP (lemmatisation, transformer sentiment models) on a larger post corpus.
