"""Streamlit helpers shared by every page: the look (CSS + small components)
and access to the cleaned data and the segmentation (cached, so it runs once).

`modules/` holds the data-mining logic and never imports Streamlit.
This file and `pages/` are the only places that do.
"""

import html

import pandas as pd
import streamlit as st

import config
from modules import clustering as cl
from modules import data_prep as dp

# ---------------------------------------------------------------------------
# The look
# ---------------------------------------------------------------------------
CSS = """
<style>
.block-container {padding-top: 2.2rem; max-width: 1240px;}
header[data-testid="stHeader"] {background: transparent;}
section[data-testid="stSidebar"] {border-right: 1px solid #ecebf7;}

/* Gradient banner at the top of every page */
.ss-hero {position: relative; overflow: hidden; border-radius: 20px; padding: 26px 32px; margin-bottom: 1.3rem;
  color: #fff; background: linear-gradient(120deg, #3b2fc9 0%, #6a4ce2 48%, #257de0 100%);
  box-shadow: 0 14px 34px -18px rgba(59,47,201,.65);}
.ss-hero::after {content: ""; position: absolute; right: -70px; top: -90px; width: 300px; height: 300px;
  border-radius: 50%; background: radial-gradient(circle, rgba(255,255,255,.25), rgba(255,255,255,0) 68%);}
.ss-hero .eyebrow {font-size: .75rem; letter-spacing: .09em; text-transform: uppercase; font-weight: 700; opacity: .8;}
.ss-hero .title {font-size: 2.05rem; font-weight: 800; line-height: 1.15; margin: .25rem 0 .4rem;}
.ss-hero .sub {font-size: 1.02rem; opacity: .92; max-width: 780px; line-height: 1.5;}
.ss-chip {display: inline-block; margin: 14px 6px 0 0; padding: 3px 12px; border-radius: 999px; font-size: .8rem;
  background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);}

/* Metric cards */
[data-testid="stMetric"] {background: #fff; border: 1px solid #e7e5f4; border-radius: 16px; padding: 14px 18px;
  box-shadow: 0 1px 3px rgba(29,27,47,.05);}
[data-testid="stMetricLabel"] p {font-size: .74rem !important; text-transform: uppercase; letter-spacing: .06em;
  font-weight: 700; color: #6b6890 !important;}
[data-testid="stMetricValue"] {font-size: 1.55rem !important; font-weight: 750; color: #1d1b2f;}

/* Section titles and "how to read" boxes */
.ss-section {margin: 1.5rem 0 .5rem;}
.ss-section .t {font-size: 1.28rem; font-weight: 750; color: #1d1b2f;}
.ss-section .s {font-size: .92rem; color: #6b6890; margin-top: .1rem;}
.ss-explain {background: #f4f2ff; border-radius: 12px; padding: 9px 14px; margin: .1rem 0 1rem;
  font-size: .88rem; color: #4a4670; line-height: 1.45;}
.ss-explain b {color: #3b2fc9;}

/* Cards (bordered containers given a key starting with "card") */
[class*="st-key-card"] {background: #fff; box-shadow: 0 1px 3px rgba(29,27,47,.05); transition: all .15s ease;}
[class*="st-key-card"]:hover {box-shadow: 0 12px 28px -16px rgba(59,47,201,.45); transform: translateY(-1px);}
.ss-tag {display: inline-block; font-size: .72rem; font-weight: 700; border-radius: 999px; padding: 2px 10px;
  margin: 0 4px 4px 0;}
.ss-tag.a {background: #e6f0fc; color: #1b64be;} .ss-tag.b {background: #fdeceb; color: #b42c2d;}
.ss-tag.m {background: #efedff; color: #4b3bc4;}

/* Numbered pipeline steps on the home page */
.ss-steps {display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: .6rem;}
.ss-step {background: #fff; border: 1px solid #e7e5f4; border-radius: 16px; padding: 14px 16px;}
.ss-step .n {width: 28px; height: 28px; border-radius: 50%; display: grid; place-items: center; margin-bottom: 8px;
  font-weight: 800; font-size: .85rem; color: #fff; background: linear-gradient(135deg, #3b2fc9, #257de0);}
.ss-step .h {font-weight: 750; color: #1d1b2f;}
.ss-step .d {font-size: .85rem; color: #6b6890; line-height: 1.4; margin-top: .15rem;}

/* Profile card (Individual Analysis) */
.ss-profile {display: grid; grid-template-columns: repeat(auto-fill, minmax(170px, 1fr)); gap: 10px 18px;}
.ss-profile .k {font-size: .72rem; text-transform: uppercase; letter-spacing: .06em; color: #6b6890; font-weight: 700;}
.ss-profile .v {font-weight: 650; color: #1d1b2f;}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {font-weight: 650;}
</style>
"""


def style() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str, eyebrow: str = "", chips: list[str] = ()) -> None:
    """The coloured banner at the top of a page."""
    chips_html = "".join(f"<span class='ss-chip'>{html.escape(c)}</span>" for c in chips)
    st.markdown(
        f"<div class='ss-hero'><div class='eyebrow'>{eyebrow}</div><div class='title'>{title}</div>"
        f"<div class='sub'>{subtitle}</div>{chips_html}</div>",
        unsafe_allow_html=True,
    )


def section(title: str, subtitle: str = "") -> None:
    """A section heading with an optional grey line under it."""
    sub = f"<div class='s'>{subtitle}</div>" if subtitle else ""
    st.markdown(f"<div class='ss-section'><div class='t'>{title}</div>{sub}</div>", unsafe_allow_html=True)


def explain(text: str) -> None:
    """A small 'how to read this' box under a chart or table."""
    st.markdown(f"<div class='ss-explain'>💡 <b>How to read this:</b> {text}</div>", unsafe_allow_html=True)


def kpis(values: dict) -> None:
    """A row of metric cards."""
    for column, (label, value) in zip(st.columns(len(values)), values.items()):
        column.metric(label, value)


def tags(*items: tuple[str, str]) -> str:
    """Small coloured labels, e.g. tags(("Dataset A", "a")). Kinds: a, b, m."""
    return "".join(f"<span class='ss-tag {kind}'>{html.escape(text)}</span>" for text, kind in items)


def plot(fig, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, key=key)


def table(df: pd.DataFrame, **kwargs) -> None:
    st.dataframe(df, width="stretch", hide_index=True, **kwargs)


def test_result(res: dict) -> None:
    """Show a hypothesis test: statistic, p-value, effect size, and the verdict."""
    c1, c2, c3 = st.columns(3)
    c1.metric(f"{res['test']} statistic", f"{res['statistic']:.3f}")
    c2.metric("p-value", f"{res['p']:.3g}")
    c3.metric(f"Effect size ({res['effect_name']})", f"{res['effect']:.3f}", res["size"],
              delta_color="off", delta_arrow="off")
    st.markdown(f"**Verdict:** {res['verdict']}")


# ---------------------------------------------------------------------------
# Data access (cached: cleaning and clustering run once, not on every click)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Reading CSV…")
def _read(path: str) -> pd.DataFrame:
    return dp.read_csv(path)


@st.cache_data(show_spinner="Cleaning Dataset A…")
def _clean_a(source: str, _raw: pd.DataFrame):
    """`source` names the file, so the cache knows when the data changed.
    The leading _ in `_raw` tells Streamlit not to hash the big table."""
    df, log = dp.clean_a(_raw)
    _save_copy(df, "dataset_a_clean.csv")
    return df, log


@st.cache_data(show_spinner="Cleaning Dataset B…")
def _clean_b(source: str, _raw: pd.DataFrame):
    df, log = dp.clean_b(_raw)
    _save_copy(df.assign(hashtag_list=df["hashtag_list"].str.join(" ")), "dataset_b_clean.csv")
    return df, log


def _save_copy(df: pd.DataFrame, name: str) -> None:
    """Keep a cleaned copy in data/processed (never touches data/raw)."""
    try:
        config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(config.PROCESSED_DIR / name, index=False)
    except OSError:
        pass


def raw_a() -> tuple[pd.DataFrame | None, str]:
    """The active raw Dataset A (an upload if there is one, else the default file)."""
    if "upload_a" in st.session_state:
        return st.session_state["upload_a"], st.session_state["upload_a_name"]
    path = dp.find_file_a()
    return (_read(str(path)), path.name) if path else (None, "not found")


def raw_b() -> tuple[pd.DataFrame | None, str]:
    if "upload_b" in st.session_state:
        return st.session_state["upload_b"], st.session_state["upload_b_name"]
    path = dp.find_file_b()
    return (_read(str(path)), path.name) if path else (None, "not found")


def data_a() -> pd.DataFrame | None:
    """Cleaned Dataset A, or None if it is missing or invalid."""
    raw, source = raw_a()
    if raw is None or dp.missing_columns(raw, config.REQUIRED_A):
        return None
    return _clean_a(source, raw)[0]


def data_b() -> pd.DataFrame | None:
    raw, source = raw_b()
    if raw is None or dp.missing_columns(raw, config.REQUIRED_B):
        return None
    return _clean_b(source, raw)[0]


def cleaning_log(which: str) -> list[str]:
    raw, source = raw_a() if which == "a" else raw_b()
    return (_clean_a if which == "a" else _clean_b)(source, raw)[1]


def need_a() -> pd.DataFrame:
    """Cleaned Dataset A, or stop the page with a friendly message."""
    df = data_a()
    if df is None:
        st.warning("Dataset A is missing or invalid. Open **Dataset Management** to load or fix it.")
        st.stop()
    return df


def need_b() -> pd.DataFrame:
    df = data_b()
    if df is None:
        st.warning("Dataset B is missing or invalid. Open **Dataset Management** to load or fix it.")
        st.stop()
    return df


@st.cache_resource(show_spinner="Trying k = 2…10 (elbow + silhouette)…", max_entries=8)
def k_scores(source: str, features: tuple, _df: pd.DataFrame) -> pd.DataFrame:
    X, _, _ = cl.scale_features(_df, list(features))
    return cl.evaluate_k(X)


@st.cache_resource(show_spinner="Running K-Means…", max_entries=8)
def kmeans(source: str, features: tuple, k: int, _df: pd.DataFrame) -> dict:
    return cl.run_kmeans(_df, list(features), k)


def segmentation() -> dict:
    """The segmentation every page shares: the user's choice from the Audience
    page, or by default the 12 behaviour features with the best-silhouette k."""
    df, source = data_a(), raw_a()[1]
    features, k = st.session_state.get("seg_choice", (tuple(config.CLUSTER_FEATURES), None))
    if k is None:
        k = cl.best_k(k_scores(source, features, df))
    return kmeans(source, features, k, df)


def sidebar_status() -> None:
    """Which datasets are loaded (bottom of the sidebar)."""
    with st.sidebar:
        for label, (raw, source) in [("A · users", raw_a()), ("B · posts", raw_b())]:
            if raw is None:
                st.markdown(f"🔴 **{label}** — not loaded")
            else:
                st.markdown(f"🟢 **{label}** · {len(raw):,} rows  \n<small>`{source}`</small>",
                            unsafe_allow_html=True)
        st.caption("The two datasets are analysed separately, never merged.")
