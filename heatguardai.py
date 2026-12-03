"""
HeatGuard AI — Urban Heatwave Early-Warning & Response System
Entry point:  streamlit run heatguardai.py
"""
import streamlit as st

from heatguard import ui

st.set_page_config(
    page_title="HeatGuard AI",
    page_icon=":material/local_fire_department:",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = {
    "Situation": [
        st.Page("views/home.py", title="City Overview", icon=":material/dashboard:", default=True),
        st.Page("views/forecast.py", url_path="forecast", title="Heat Forecast", icon=":material/thermostat:"),
        st.Page("views/map.py", url_path="map", title="Risk Map", icon=":material/map:"),
    ],
    "Response": [
        st.Page("views/ranking.py", url_path="ranking", title="Vulnerability Ranking", icon=":material/leaderboard:"),
        st.Page("views/actions.py", url_path="actions", title="Action Plan", icon=":material/checklist:"),
        st.Page("views/explain.py", url_path="explain", title="Explain a Ward", icon=":material/insights:"),
    ],
    "Evidence": [
        st.Page("views/model.py", url_path="model", title="Heat Model (ML)", icon=":material/model_training:"),
        st.Page("views/robustness.py", url_path="robustness", title="Robustness Check", icon=":material/balance:"),
        st.Page("views/history.py", url_path="history", title="Climate History", icon=":material/show_chart:"),
        st.Page("views/method.py", url_path="method", title="Method & Data", icon=":material/menu_book:"),
    ],
}
nav = st.navigation(pages)

ui.apply_style()
ui.sidebar_brand()
st.session_state["_ctx"] = ui.build_context()

nav.run()
