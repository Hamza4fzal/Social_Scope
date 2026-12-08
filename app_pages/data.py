"""Dataset Management: load or upload the data, check it, and see how it was cleaned."""

import pandas as pd
import streamlit as st

import config
from modules import data_prep as dp
from utils import charts, ui

ui.hero("Dataset Management", "Check the data before analysing it: is every column there, "
        "what type is it, what does cleaning change, and where are the outliers? "
        "The original files in <code>data/raw/</code> are never modified.", eyebrow="Overview · Step 1")
ss = st.session_state


def column_role(column: str) -> str:
    """How a Dataset A column is used in the analysis (from config.py)."""
    groups = [
        ("ID (never a model input)", [config.ID]), ("date", [config.DATE]),
        ("behaviour · clustering feature", config.CLUSTER_FEATURES),
        ("behaviour", config.EXTRA_NUMERIC + config.CATEGORICAL),
        ("demographic", config.DEMOGRAPHICS), ("outcome", config.OUTCOMES),
        ("sensitive (never modelled)", config.SENSITIVE), ("engineered (new)", list(config.ENGINEERED)),
    ]
    return next((name for name, cols in groups if column in cols), "not used")


def forget_results() -> None:
    """New data = old segments, rules and models no longer apply."""
    for k in ("seg_choice", "last_segmentation", "last_prediction", "last_rules"):
        ss.pop(k, None)


def upload_box(key: str, label: str) -> None:
    """File uploader + reset button. An upload replaces the default file for this session."""
    c1, c2 = st.columns([4, 1], vertical_alignment="bottom")
    version = ss.get(f"uploader_version_{key}", 0)  # a new key empties the uploader
    up = c1.file_uploader(label, type="csv", key=f"uploader_{key}_{version}")
    name = f"upload: {up.name} ({up.size:,} bytes)" if up is not None else None
    if up is not None and ss.get(f"upload_{key}_name") != name:
        try:
            ss[f"upload_{key}"] = dp.read_csv(up)
            ss[f"upload_{key}_name"] = name  # also the cache key for this data
            forget_results()
            st.rerun()
        except dp.DataError as exc:
            st.error(f"Could not use this file: {exc}")
    if c2.button("Use default file", key=f"reset_{key}", width="stretch"):
        ss.pop(f"upload_{key}", None)
        ss.pop(f"upload_{key}_name", None)
        forget_results()
        ss[f"uploader_version_{key}"] = version + 1
        st.rerun()


def overview(raw: pd.DataFrame, required: list[str], with_roles: bool) -> bool:
    """Validation + quick facts + column table. Returns True if the data is usable."""
    missing = dp.missing_columns(raw, required)
    if missing:
        st.error("These required columns are missing, so this file cannot be analysed: "
                 + ", ".join(f"`{c}`" for c in missing))
    else:
        st.success(f"All {len(required)} required columns are present.", icon=":material/check_circle:")
    ui.kpis({"Rows": f"{len(raw):,}", "Columns": raw.shape[1],
             "Duplicate rows": int(raw.duplicated().sum()), "Missing cells": int(raw.isna().sum().sum())})
    st.markdown("**First 10 rows**")
    st.dataframe(raw.head(10), width="stretch")
    info = pd.DataFrame({"column": raw.columns, "type": raw.dtypes.astype(str).to_numpy(),
                         "distinct values": raw.nunique().to_numpy(), "missing": raw.isna().sum().to_numpy()})
    if with_roles:
        info["used as"] = info["column"].map(column_role)
    with st.expander("All columns: type, distinct values and how each is used"):
        ui.table(info, height=420)
    return not missing


tab_a, tab_b = st.tabs(["👥 Dataset A · User behaviour", "💬 Dataset B · Sentiment posts"])

with tab_a:
    upload_box("a", "Upload a different user-behaviour CSV (optional, must have the same columns)")
    raw, source = ui.raw_a()
    if raw is None:
        st.warning("No Dataset A found. Put `social_media_user_behavior.csv` in `data/raw/` or upload one.")
    else:
        st.caption(f"Source: `{source}`")
        if overview(raw, config.REQUIRED_A, with_roles=True):
            df = ui.data_a()
            ui.section("Cleaning log", "Every change made to the data, in order.")
            for line in ui.cleaning_log("a"):
                st.markdown(f"✅ {line}")

            ui.section("Outliers (IQR rule)", "Reported, not removed: unusual users are still real users.")
            outliers = dp.outlier_report(df, config.CLUSTER_FEATURES)
            left, right = st.columns([3, 2])
            with left:
                ui.table(outliers)
            with right:
                ui.plot(charts.bar(outliers, "column", "outliers %", "Share of outliers per column",
                                   horizontal=True, y_label="% of users", height=420))
            ui.explain("A value is an outlier if it is more than 1.5 × IQR below the 1st quartile or "
                       "above the 3rd. Followers are very skewed, so clustering applies log(1 + x) to them.")
            st.download_button("⬇️ Download cleaned Dataset A", df.to_csv(index=False).encode(),
                               "dataset_a_clean.csv", "text/csv")

with tab_b:
    upload_box("b", "Upload a different sentiment CSV (optional, must have the same columns)")
    raw, source = ui.raw_b()
    if raw is None:
        st.warning("No Dataset B found. Put `sentimentdataset.csv` in `data/raw/` or upload one.")
    else:
        st.caption(f"Source: `{source}`")
        if overview(raw, config.REQUIRED_B, with_roles=False):
            df = ui.data_b()
            ui.section("Cleaning log")
            for line in ui.cleaning_log("b"):
                st.markdown(f"✅ {line}")
            once = int((df["User"].value_counts() == 1).sum())
            st.info(f"{df['User'].nunique():,} different users wrote {len(df):,} posts, and {once:,} of "
                    "them posted only once. So Dataset B is used for post-level analysis, not user profiles.")
            st.download_button("⬇️ Download cleaned Dataset B",
                               df.assign(hashtag_list=df["hashtag_list"].str.join(" ")).to_csv(index=False).encode(),
                               "dataset_b_clean.csv", "text/csv")
