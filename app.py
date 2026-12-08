"""SocialScope: data mining on social media behaviour and sentiment.

Run with:   streamlit run app.py

This file is only the "menu": it sets up the page, applies the style, and
lists the pages in the sidebar. Each page lives in its own file in app_pages/.
"""

import streamlit as st

from utils import ui

st.set_page_config(page_title="SocialScope", page_icon="assets/icon.svg", layout="wide")
st.logo("assets/logo.svg", icon_image="assets/icon.svg", size="large")
ui.style()

menu = st.navigation({
    "Overview": [
        st.Page("app_pages/home.py", title="Home", icon=":material/home:", default=True),
        st.Page("app_pages/dashboard.py", title="Dashboard", icon=":material/dashboard:"),
        st.Page("app_pages/data.py", title="Dataset Management", icon=":material/database:"),
    ],
    "Analysis": [
        st.Page("app_pages/individual.py", title="Individual Analysis", icon=":material/person:"),
        st.Page("app_pages/audience.py", title="Audience Analysis", icon=":material/groups:"),
        st.Page("app_pages/rules.py", title="Association Rules", icon=":material/hub:"),
        st.Page("app_pages/prediction.py", title="Engagement Prediction", icon=":material/model_training:"),
        st.Page("app_pages/sentiment.py", title="Sentiment & Time", icon=":material/mood:"),
    ],
    "Results": [
        st.Page("app_pages/reports.py", title="Reports", icon=":material/summarize:"),
        st.Page("app_pages/about.py", title="About & Methods", icon=":material/menu_book:"),
    ],
})
ui.sidebar_status()
menu.run()
