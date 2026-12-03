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
def apply_style():
    st.markdown(
        """
        <style>
        [data-testid="stSidebar"] {background-color: #1a1a2e;}
        [data-testid="stSidebar"] * {color: #eeeeee;}
        [data-testid="stSidebar"] [data-baseweb="select"] * {color: #1a1a2e;}
        .hg-badge {display:inline-block; padding:2px 10px; border-radius:12px;
                   color:#fff; font-weight:600; font-size:0.85rem;}
        .hg-banner {padding:0.9rem 1.1rem; border-radius:10px; color:#fff;
                    margin-bottom:0.8rem; font-size:1.02rem;}
        div[data-testid="stMetric"] {background: rgba(127,127,127,0.07);
                    border-radius:10px; padding:0.6rem 0.8rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )


def badge(level: str, text: str | None = None) -> str:
    color = config.LEVEL_COLORS.get(level) or config.VULN_COLORS.get(level, "#888")
    text_color = "#222" if level in ("YELLOW", "Moderate") else "#fff"
    return (f'<span class="hg-badge" style="background:{color};color:{text_color}">'
            f'{text or level}</span>')


def risk_text(level: str) -> str:
    return f"{level} · {config.RISK_LABELS[level]}"


def banner(level: str, html: str):
    color = config.LEVEL_COLORS[level]
    text_color = "#222" if level == "YELLOW" else "#fff"
    st.markdown(f'<div class="hg-banner" style="background:{color};color:{text_color}">{html}</div>',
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
        st.error(f"❌ {e}")
        st.stop()

    weights = st.session_state.setdefault("weights", dict(config.DEFAULT_WEIGHTS))
    scored, topsis_result = score_vulnerability(wards, weights)

    forecast = get_forecast(wards, history, now.date(), load_normals())
    daily = forecast["daily"]
    city = _city_daily(daily)

    # ── Sidebar: hazard scenario ──
    st.sidebar.markdown("### 🌡️ Hazard scenario")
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
        f"City hazard: {badge(city_hazard)} &nbsp; peak HI **{city_hi:.1f} °C**",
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
