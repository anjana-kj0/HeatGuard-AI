"""
Shared Streamlit UI pieces: styling, sidebar scenario controls, and the
`Context` object every page reads so all pages show the same numbers.
"""
from dataclasses import dataclass
from datetime import datetime

import pandas as pd
import pytz
import streamlit as st

from . import config
from .data import DataError, load_history, load_normals, load_wards
from .heat import hazard_level
from .model import ModelReport, train
from .risk import add_today_risk, score_vulnerability
from .topsis import TopsisResult
from .weather import get_forecast

PEAK_OPTION = "7-day peak"


@dataclass
class Context:
    wards: pd.DataFrame          # scored wards + today's HAZARD / RISK
    topsis: TopsisResult
    weights: dict
    forecast: dict               # see weather.get_forecast
    city_daily: pd.DataFrame     # one row per day, city-wide
    scenario: str                # "live" or "simulated"
    day_label: str               # what the hazard refers to, e.g. "Sun 29 Nov"
    city_hi: float               # city peak heat index for the selected day/scenario
    city_hazard: str
    model: ModelReport
    now: datetime


# ── Styling ──────────────────────────────────────────────────────────
# Badge text colours: a darker shade of each level colour, readable on a light tint.
_INK = {
    "GREEN": "#1d6b3e", "YELLOW": "#7a5d00", "ORANGE": "#9a4a0b", "RED": "#a61b1b",
    "Low": "#2f6655", "Moderate": "#7a5d00", "High": "#9a4a0b", "Very High": "#8f1d18",
}


def _register_plotly_template():
    import plotly.graph_objects as go
    import plotly.io as pio
    pio.templates["heatguard"] = go.layout.Template(layout=dict(
        font=dict(family="Source Sans Pro, Segoe UI, sans-serif", size=13, color="#374151"),
        title=dict(font=dict(size=15, color="#111827")),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="#eef0f3", linecolor="#d1d5db", zeroline=False),
        yaxis=dict(gridcolor="#eef0f3", linecolor="#d1d5db", zeroline=False),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="white", font_size=12),
        colorway=["#c2410c", "#2563eb", "#0f766e", "#7c3aed", "#b45309", "#64748b"],
    ))
    pio.templates.default = "plotly_white+heatguard"


def apply_style():
    _register_plotly_template()
    st.markdown(
        """
        <style>
        .block-container {padding-top: 2.2rem; max-width: 1280px;}
        h1 {font-weight: 700; letter-spacing: -0.01em;}
        h2, h3, h4 {font-weight: 650; letter-spacing: -0.005em;}
        [data-testid="stSidebarHeader"] img {height: 2.1rem !important;}
        .hg-badge {display:inline-block; padding:1px 9px; border-radius:999px;
                   font-weight:600; font-size:.78rem; letter-spacing:.01em; white-space:nowrap;}
        .hg-banner {padding:.85rem 1.1rem; border-radius:10px; margin:.2rem 0 1rem 0;
                    font-size:1rem; color:#1f2937; border-left:5px solid;}
        table.hg-table {width:100%; border-collapse:collapse; font-size:.92rem;}
        table.hg-table th {text-align:left; font-weight:600; color:#6b7280; font-size:.8rem;
                           text-transform:uppercase; letter-spacing:.03em; padding:.45rem .5rem;
                           border-bottom:1px solid #e5e7eb;}
        table.hg-table td {padding:.5rem .5rem; border-bottom:1px solid #f1f2f4;}
        div[data-testid="stMetric"] {border:1px solid #e5e7eb; border-radius:10px; padding:.65rem .85rem;
                                     background:#ffffff;}
        div[data-testid="stMetricLabel"] p {color:#6b7280; font-size:.82rem;}
        .hg-day {text-align:center; border:1px solid #e5e7eb; border-radius:10px; padding:.6rem .2rem;}
        .hg-day b {font-size:.85rem; color:#374151;}
        .hg-day .big {font-size:1.45rem; font-weight:700; color:#111827; line-height:1.6;}
        .hg-day small {color:#6b7280;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def sidebar_brand():
    """Logo at the very top of the sidebar (above the page menu)."""
    root = config.ROOT / "assets"
    st.logo(str(root / "logo.svg"), size="large", icon_image=str(root / "icon.svg"))


def badge(level: str, text: str | None = None) -> str:
    color = config.LEVEL_COLORS.get(level) or config.VULN_COLORS.get(level, "#888888")
    ink = _INK.get(level, "#374151")
    return (f'<span class="hg-badge" style="background:{color}26;color:{ink};'
            f'box-shadow:inset 0 0 0 1px {color}55">{text or level}</span>')


def risk_text(level: str) -> str:
    return f"{level} · {config.RISK_LABELS[level]}"


def banner(level: str, html: str):
    color = config.LEVEL_COLORS[level]
    st.markdown(f'<div class="hg-banner" style="background:{color}14;border-left-color:{color}">{html}</div>',
                unsafe_allow_html=True)


def page_header(title: str, ctx: "Context", subtitle: str | None = None):
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    scenario = "Simulated heatwave" if ctx.scenario == "simulated" else ctx.forecast["source"]
    st.caption(
        f"Hazard shown for **{ctx.day_label}** · {scenario} · "
        f"page loaded {ctx.now:%d %b %Y, %I:%M %p} IST"
    )


# ── Context ──────────────────────────────────────────────────────────
def _city_daily(daily: pd.DataFrame) -> pd.DataFrame:
    city = daily.groupby("Date").agg(
        HI_max=("HI_max", "max"),
        HI_median=("HI_max", "median"),
        T_max=("T_max", "max"),
        T_min=("T_min", "min"),
        RH_mean=("RH_mean", "mean"),
        Precip_mm=("Precip_mm", "mean"),
        Wind_max=("Wind_max", "max"),
    ).reset_index()
    order = {l: i for i, l in enumerate(config.HAZARD_LEVELS)}
    if "Hazard" in daily:
        city["Hazard"] = daily.groupby("Date")["Hazard"].agg(lambda s: max(s, key=order.get)).values
        city["Tmax_Anom"] = daily.groupby("Date")["Tmax_Anom"].max().values if "Tmax_Anom" in daily else None
        city["Normal_Tmax"] = daily.groupby("Date")["Normal_Tmax"].mean().values if "Normal_Tmax" in daily else None
        city["Driver"] = daily.groupby("Date")["Hazard_Driver"].agg(
            lambda s: ", ".join(sorted({x for v in s for x in v.split(", ") if x != "—"})) or "—").values
    else:
        city["Hazard"] = city["HI_max"].apply(hazard_level)
    city["Label"] = pd.to_datetime(city["Date"]).dt.strftime("%a %d %b")
    return city


@st.cache_resource(show_spinner="Training surface-temperature model…")
def load_model(_wards: pd.DataFrame, key: int) -> ModelReport:
    return train(_wards)


def build_context() -> Context:
    """Load data, draw the sidebar scenario controls, compute everything once per run."""
    now = datetime.now(pytz.timezone(config.TIMEZONE))

    try:
        wards = load_wards()
        history = load_history()
    except DataError as e:
        st.error(str(e), icon=":material/error:")
        st.stop()

    weights = st.session_state.setdefault("weights", dict(config.DEFAULT_WEIGHTS))
    scored, topsis_result = score_vulnerability(wards, weights)

    forecast = get_forecast(wards, history, now.date(), load_normals())
    daily = forecast["daily"]
    city = _city_daily(daily)

    # ── Sidebar: hazard scenario ──
    st.sidebar.markdown("#### :material/tune: Hazard scenario")
    scenario = st.sidebar.radio(
        "Heat hazard source", ["Live forecast", "Simulated heatwave"], key="scenario",
        help="Use the real forecast, or simulate a heatwave to rehearse the response.",
    )
    if scenario == "Live forecast":
        options = list(city["Label"]) + [PEAK_OPTION]
        day_label = st.sidebar.selectbox("Forecast day", options, key="forecast_day")
        if day_label == PEAK_OPTION:
            ranked = daily.assign(_r=daily["Hazard"].map({l: i for i, l in enumerate(config.HAZARD_LEVELS)}))
            idx = ranked.sort_values(["_r", "HI_max"]).groupby("Ward").tail(1).index
            day_hazard = daily.loc[idx, ["Ward", "HI_max", "Hazard"]]
        else:
            day = city.loc[city["Label"] == day_label, "Date"].iloc[0]
            day_hazard = daily.loc[daily["Date"] == day, ["Ward", "HI_max", "Hazard"]]
        city_hi = float(day_hazard["HI_max"].max())
        mode = "live"
        if not forecast["live"]:
            st.sidebar.warning("Live forecast unavailable — showing climatological averages.")
    else:
        city_hi = st.sidebar.slider(
            "Peak Heat Index (°C)", 30, 62, 48, key="sim_hi",
            help="IMD colour code: Yellow > 35 °C, Orange > 45 °C, Red > 55 °C",
        )
        day_hazard = pd.DataFrame({
            "Ward": wards["Ward"], "HI_max": float(city_hi), "Hazard": hazard_level(city_hi),
        })
        day_label = f"simulated day (HI {city_hi} °C)"
        mode = "simulated"

    order = {l: i for i, l in enumerate(config.HAZARD_LEVELS)}
    city_hazard = max(day_hazard["Hazard"], key=order.get) if mode == "live" else hazard_level(city_hi)
    st.sidebar.markdown(
        f"City hazard {badge(city_hazard)} &nbsp; peak Heat Index **{city_hi:.1f} °C**",
        unsafe_allow_html=True,
    )

    return Context(
        wards=add_today_risk(scored, day_hazard),
        topsis=topsis_result,
        weights=weights,
        forecast=forecast,
        city_daily=city,
        scenario=mode,
        day_label=day_label,
        city_hi=city_hi,
        city_hazard=city_hazard,
        model=load_model(wards, int(pd.util.hash_pandas_object(wards).sum())),
        now=now,
    )


def get_context() -> Context:
    ctx = st.session_state.get("_ctx")
    if ctx is None:
        st.error("App context not initialised — run the app with `streamlit run heatguardai.py`.")
        st.stop()
    return ctx


def footer():
    st.divider()
    st.caption(
        "HeatGuard AI — decision support for urban heatwave preparedness · "
        "Weather: [Open-Meteo](https://open-meteo.com/) (CC BY 4.0) · "
        "Heat Index: NWS algorithm, IMD experimental colour codes"
    )
