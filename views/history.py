"""Climate History — how Bengaluru's heat has changed, 1901–2026."""
import calendar

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats

from heatguard import config, ui
from heatguard.data import load_history, load_long_term, load_normals
from heatguard.hazard import classify
from heatguard.heat import hazard_level, heat_index_c, rh_at_tmax

ctx = ui.get_context()
h = load_history()
lt = load_long_term()


@st.cache_data(show_spinner=False)
def classified_history(_h: pd.DataFrame, n: int) -> pd.DataFrame:
    d = pd.DataFrame({"Ward": "city", "Date": _h["DATE"].dt.date, "T_max": _h["T2M_MAX"],
                      "T_min": _h["T2M_MIN"], "HI_max": _h["HEAT_INDEX"]})
    c = classify(d, load_normals(bias_correct=False))  # ERA5 history vs ERA5's own normals
    c["YEAR"] = pd.to_datetime(c["Date"]).dt.year
    return c


def trend(x, y, per: int):
    r = stats.linregress(x, y)
    t = stats.t.ppf(0.975, len(x) - 2)
    return r.slope * per, (r.slope - t * r.stderr) * per, (r.slope + t * r.stderr) * per, r.pvalue, r


def p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


c = classified_history(h, len(h))
annual = h.groupby("YEAR").agg(T_max=("T2M_MAX", "mean"), T_min=("T2M_MIN", "mean"),
                               days=("DATE", "count")).reset_index()
full = annual[annual["days"] >= 330].copy()
y0, y1 = int(full["YEAR"].min()), int(full["YEAR"].max())
alerts = c[c["Hazard"] != "GREEN"].groupby("YEAR").size().reindex(full["YEAR"], fill_value=0)
full["Alert days"] = alerts.values

tx = trend(full["YEAR"], full["T_max"], 10)
tn = trend(full["YEAR"], full["T_min"], 10)
ta = trend(full["YEAR"], full["Alert days"], 10)

ui.page_header("Climate History", ctx, f"ERA5 daily weather {h['DATE'].min():%Y}–{h['DATE'].max():%Y} "
                                          f"({len(h):,} days) plus monthly temperature since 1901")

k1, k2, k3, k4 = st.columns(4)
k1.metric(f"Daytime highs, per decade", f"{tx[0]:+.2f} °C", help=f"{y0}–{y1}; 95 % CI {tx[1]:+.2f} to {tx[2]:+.2f}; {p_text(tx[3])}")
k2.metric(f"Night-time lows, per decade", f"{tn[0]:+.2f} °C", help=f"{y0}–{y1}; 95 % CI {tn[1]:+.2f} to {tn[2]:+.2f}; {p_text(tn[3])}")
k3.metric("Heat-alert days, per decade", f"{ta[0]:+.0f} days", help=f"Days at Yellow or above under the Karnataka HAP rules; {p_text(ta[3])}")
worst = full.loc[full["Alert days"].idxmax()]
k4.metric("Worst year", f"{int(worst['YEAR'])}", f"{int(worst['Alert days'])} alert days", delta_color="off")

# ── Is it warming? ───────────────────────────────────────────────────
st.markdown("### Is Bengaluru getting hotter? Yes — and nights faster than days")
lines = [
    f"- **{y0}–{y1} ({len(full)} years, ERA5):** daytime highs rose **{tx[0]:+.2f} °C per decade** "
    f"(95 % CI {tx[1]:+.2f} to {tx[2]:+.2f}; {p_text(tx[3])}) and night-time lows rose **{tn[0]:+.2f} °C per decade** "
    f"({p_text(tn[3])}). Warmer nights stop the body recovering from daytime heat.",
    f"- Days that would trigger a heat alert under the Karnataka Heat Action Plan rules (heat season, "
    f"March–June) changed by **{ta[0]:+.0f} per decade** ({p_text(ta[3])}"
    + ("" if ta[3] < 0.05 else " — not statistically significant: hot years like 2016 and 2024 stand out, "
       "but alert counts swing too much year to year to show a clear trend") + ").",
]
if lt is not None:
    tl = trend(lt["YEAR"], lt["T_MEAN"], 100)
    lines.append(f"- **1901–2002 (Open Bangalore monthly series):** mean temperature rose **{tl[0]:+.2f} °C per century** "
                 f"({p_text(tl[3])}) — the warming is long-term, and it has sped up.")
lines.append("- Short windows mislead: 2013–2024 alone shows no significant trend because hot El Niño years "
             "(2016, 2024) and cool, wet La Niña years (2020–22) dominate. Climate trends need 30+ years.")
st.markdown("\n".join(lines))

fig = go.Figure()
fig.add_trace(go.Scatter(x=full["YEAR"], y=full["T_max"], name="Mean daily high", mode="lines+markers",
                         line=dict(color="#d63031", width=3)))
fig.add_trace(go.Scatter(x=full["YEAR"], y=tx[4].intercept + tx[4].slope * full["YEAR"], mode="lines",
                         name=f"Trend {tx[0]:+.2f} °C/decade", line=dict(color="#d63031", dash="dash")))
fig.add_trace(go.Scatter(x=full["YEAR"], y=full["T_min"], name="Mean daily low", mode="lines+markers",
                         line=dict(color="#2980b9", width=3), yaxis="y2"))
fig.add_trace(go.Scatter(x=full["YEAR"], y=tn[4].intercept + tn[4].slope * full["YEAR"], mode="lines",
                         name=f"Trend {tn[0]:+.2f} °C/decade", line=dict(color="#2980b9", dash="dash"), yaxis="y2"))
fig.update_layout(height=360, plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.25),
                  yaxis=dict(title="Daily high °C", color="#d63031"),
                  yaxis2=dict(title="Daily low °C", overlaying="y", side="right", color="#2980b9", showgrid=False))
st.plotly_chart(fig, use_container_width=True)

if lt is not None:
    with st.expander(icon=":material/history:", label="Longer view: 1901–2002 monthly mean temperature"):
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=lt["YEAR"], y=lt["T_MEAN"], mode="lines", name="Annual mean",
                                 line=dict(color="#e67e22")))
        fig.add_trace(go.Scatter(x=lt["YEAR"], y=tl[4].intercept + tl[4].slope * lt["YEAR"], mode="lines",
                                 name=f"Trend {tl[0]:+.2f} °C/century", line=dict(color="#d63031", dash="dash")))
        fig.update_layout(height=280, yaxis_title="°C", plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.3))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Open Bangalore data repository (ODbL). Daily mean, not maximum, temperature.")

# ── Alert days per year ──────────────────────────────────────────────
st.markdown("### Heat-alert days per year (Karnataka Heat Action Plan rules)")
st.caption("Each heat-season day (March–June) is rated on Heat Index, temperature above the 1991–2020 normal and "
           "warm nights; the worst indicator sets the level, and Orange needs two High days in a row — the same rules "
           "the live forecast uses. Outside the season only the Heat Index counts.")
counts = c.groupby(["YEAR", "Hazard"]).size().reset_index(name="Days")
counts = counts[counts["Hazard"] != "GREEN"]
fig = px.bar(counts, x="YEAR", y="Days", color="Hazard", color_discrete_map=config.LEVEL_COLORS,
             category_orders={"Hazard": config.HAZARD_LEVELS[::-1]})
fig.add_trace(go.Scatter(x=full["YEAR"], y=ta[4].intercept + ta[4].slope * full["YEAR"], mode="lines",
                         name=f"Trend {ta[0]:+.0f} days/decade", line=dict(color="#333", dash="dash")))
fig.update_layout(height=360, plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=1.02, yanchor="bottom", title=None))
st.plotly_chart(fig, use_container_width=True)

drivers = c[c["Hazard"] != "GREEN"]
share = {name: drivers["Hazard_Driver"].str.contains(name).mean() * 100
         for name in ["Above-normal temperature", "Warm night", "Heat Index"]}
st.caption("What triggers alerts: " + " · ".join(f"{k} {v:.0f} %" for k, v in share.items()) +
           " of alert days (a day can have more than one trigger). Bengaluru's humidity-adjusted Heat Index rarely "
           "reaches IMD's thresholds, which is why the plan's temperature-anomaly and warm-night indicators matter here.")

# ── Seasonal cycle ───────────────────────────────────────────────────
st.markdown("### Seasonal cycle — when does heat stress happen?")
c["MONTH"] = pd.to_datetime(c["Date"]).dt.month
recent = c[c["YEAR"] >= y1 - 9]
monthly = h[h["YEAR"] >= y1 - 9].groupby("MONTH").agg(T_max=("T2M_MAX", "mean"), T_min=("T2M_MIN", "mean")).reset_index()
monthly["pct_alert"] = recent.groupby("MONTH")["Hazard"].apply(lambda s: (s != "GREEN").mean() * 100).values
monthly["Month"] = monthly["MONTH"].apply(lambda m: calendar.month_abbr[m])
fig = go.Figure()
fig.add_trace(go.Bar(x=monthly["Month"], y=monthly["pct_alert"], name="% alert days", yaxis="y2",
                     marker_color="rgba(230,126,34,0.35)"))
fig.add_trace(go.Scatter(x=monthly["Month"], y=monthly["T_max"], name="Mean daily high °C", mode="lines+markers",
                         line=dict(color="#d63031", width=3)))
fig.add_trace(go.Scatter(x=monthly["Month"], y=monthly["T_min"], name="Mean daily low °C", mode="lines+markers",
                         line=dict(color="#2980b9", width=3)))
fig.update_layout(height=340, plot_bgcolor="rgba(0,0,0,0)", yaxis=dict(title="°C"),
                  yaxis2=dict(title="% of days", overlaying="y", side="right", range=[0, 100], showgrid=False),
                  legend=dict(orientation="h", y=-0.2), title=dict(text=f"Last 10 years ({y1 - 9}–{y1})", font=dict(size=13)))
st.plotly_chart(fig, use_container_width=True)
st.caption("The Karnataka heat season runs 1 March – 30 June; outside it only the Heat Index can raise an alert, "
           "and in Bengaluru it almost never does.")

# ── Hottest days ─────────────────────────────────────────────────────
st.markdown("### 10 hottest days on record (ERA5)")
top = h.nlargest(10, "T2M_MAX")[["DATE", "T2M_MAX", "T2M_MIN", "RH2M", "RH_AT_TMAX", "HEAT_INDEX"]]
top["DATE"] = top["DATE"].dt.strftime("%d %b %Y")
st.dataframe(top.rename(columns={"DATE": "Date", "T2M_MAX": "Max °C", "T2M_MIN": "Min °C",
                                 "RH2M": "Daily mean RH %", "RH_AT_TMAX": "RH at peak %",
                                 "HEAT_INDEX": "Peak Heat Index °C"}).round(1),
             hide_index=True, use_container_width=True)
st.caption("ERA5 is a ~25 km reanalysis; it smooths extremes, so station records (e.g. HAL airport) run 1–2 °C higher.")

# ── Method note + live validation ────────────────────────────────────
with st.expander(icon=":material/info:", label="How the historical Heat Index is estimated (and checked)", expanded=False):
    naive_days = (h["HEAT_INDEX_NAIVE"].apply(hazard_level) != "GREEN").groupby(h["YEAR"]).sum().mean()
    hi_days = (h["HAZARD"] != "GREEN").groupby(h["YEAR"]).sum().mean()
    st.markdown(
        f"""
The daily data has one humidity value per day (the daily **mean**). Humidity is lowest in the afternoon, so
pairing the day's maximum temperature with its mean humidity overstates the Heat Index.

HeatGuard assumes the **dew point** (the air's moisture content) stays roughly constant through the day. It works
out the dew point from the daily mean temperature and humidity, then the humidity at the maximum temperature
(Magnus formula).

| Method | RH used (avg) | Avg peak Heat Index | Days/year with HI > 35 °C |
|---|---|---|---|
| Naive (T max + mean RH) | {h['RH2M'].mean():.0f} % | {h['HEAT_INDEX_NAIVE'].mean():.1f} °C | {naive_days:.0f} |
| **Dew-point method (used)** | {h['RH_AT_TMAX'].mean():.0f} % | {h['HEAT_INDEX'].mean():.1f} °C | {hi_days:.0f} |
"""
    )
    hourly = ctx.forecast.get("hourly")
    if hourly is not None:
        hourly = hourly.dropna(subset=["temp", "rh"]).copy()
        hourly["Date"] = hourly["time"].dt.date
        day = hourly.groupby(["Ward", "Date"]).agg(t_max=("temp", "max"), t_min=("temp", "min"),
                                                   rh=("rh", "mean"), true_hi=("HI", "max")).reset_index()
        day["dew"] = [heat_index_c(a, rh_at_tmax(a, b, r)) for a, b, r in zip(day.t_max, day.t_min, day.rh)]
        day["naive"] = [heat_index_c(a, r) for a, r in zip(day.t_max, day.rh)]
        st.markdown("**Check against this week's hourly forecast** (true value = highest hourly Heat Index):")
        st.dataframe(pd.DataFrame({
            "Method": ["Naive", "Dew-point (used)"],
            "Mean error °C": [(day["naive"] - day["true_hi"]).mean(), (day["dew"] - day["true_hi"]).mean()],
            "Mean absolute error °C": [(day["naive"] - day["true_hi"]).abs().mean(),
                                       (day["dew"] - day["true_hi"]).abs().mean()],
        }).round(2), hide_index=True)
    else:
        st.caption("A live check against hourly data appears here when the live forecast is available.")

ui.footer()
