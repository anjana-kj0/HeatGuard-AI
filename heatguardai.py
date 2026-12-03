"""
HeatGuard AI — Urban Heatwave Early-Warning & Response System
Entry point:  streamlit run heatguardai.py
"""
import streamlit as st

from heatguard import ui

st.set_page_config(
    page_title="HeatGuard AI",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = {
    "Situation": [
        st.Page("views/home.py", title="City Overview", icon="🏠", default=True),
        st.Page("views/forecast.py", url_path="forecast", title="Heat Forecast", icon="🚨"),
        st.Page("views/map.py", url_path="map", title="Risk Map", icon="🗺️"),
    ],
    "Response": [
        st.Page("views/ranking.py", url_path="ranking", title="Vulnerability Ranking", icon="📍"),
        st.Page("views/actions.py", url_path="actions", title="Action Plan", icon="🚑"),
        st.Page("views/explain.py", url_path="explain", title="Explain a Ward", icon="🧠"),
    ],
    "Evidence": [
        st.Page("views/model.py", url_path="model", title="Heat Model (ML)", icon="🤖"),
        st.Page("views/robustness.py", url_path="robustness", title="Robustness Check", icon="🎯"),
        st.Page("views/history.py", url_path="history", title="Climate History", icon="📈"),
        st.Page("views/method.py", url_path="method", title="Method & Data", icon="📘"),
    ],
}
nav = st.navigation(pages)

ui.apply_style()
st.sidebar.markdown("## 🔥 HeatGuard AI")
st.sidebar.caption("Urban Heatwave Early-Warning & Response · 198 BBMP wards")
st.session_state["_ctx"] = ui.build_context()

nav.run()
