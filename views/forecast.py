"""Heat Forecast — 7-day ward-level Heat Index with IMD colour codes."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from heatguard import config, ui

ctx = ui.get_context()
city = ctx.city_daily
daily = ctx.forecast["daily"]

ui.page_header("Heat Forecast — next 7 days", ctx,
               "Peak hourly Heat Index (feels-like temperature) for every ward")

if ctx.forecast["live"]:
    st.success(ctx.forecast["source"], icon=":material/cloud_done:")
else:
    st.warning(
        "Live forecast unavailable — showing the **ERA5 1991–2026 average** for these "
        "dates (same value for every ward). Not a forecast.",
        icon=":material/cloud_off:",
    )
    with st.expander("Technical detail"):
        st.code(ctx.forecast.get("error", "unknown error"))

# ── Day cards ────────────────────────────────────────────────────────
cols = st.columns(len(city))
for col, (_, d) in zip(cols, city.iterrows()):
    col.markdown(
        f"<div class='hg-day'><b>{d['Label']}</b><br>"
        f"<div class='big'>{d['HI_max']:.0f}°</div>{ui.badge(d['Hazard'])}<br>"
        f"<small>air {d['T_max']:.0f}° / {d['T_min']:.0f}°</small></div>",
        unsafe_allow_html=True,
    )

# ── City chart ───────────────────────────────────────────────────────
st.markdown("### City Heat Index trend")
ymax = max(45, city["HI_max"].max() + 5)
fig = go.Figure()
for lvl, lo, hi in [("GREEN", 0, 35), ("YELLOW", 35, 45), ("ORANGE", 45, 55), ("RED", 55, 70)]:
    if lo >= ymax:
        continue
    fig.add_hrect(y0=lo, y1=min(hi, ymax), fillcolor=config.LEVEL_COLORS[lvl], opacity=0.08, line_width=0,
                  annotation_text=lvl.title(), annotation_position="top left",
                  annotation_font=dict(size=10, color="#6b7280"))
fig.add_trace(go.Scatter(x=city["Label"], y=city["HI_max"], name="Peak HI (hottest ward)",
                         mode="lines+markers", line=dict(color="#d63031", width=3),
                         marker=dict(size=11, color=[config.LEVEL_COLORS[h] for h in city["Hazard"]],
                                     line=dict(width=2, color="white"))))
fig.add_trace(go.Scatter(x=city["Label"], y=city["HI_median"], name="Peak HI (median ward)",
                         mode="lines", line=dict(color="#e67e22", dash="dash")))
fig.add_trace(go.Scatter(x=city["Label"], y=city["T_max"], name="Max air temperature",
                         mode="lines", line=dict(color="#777", dash="dot")))
if "Normal_Tmax" in city and city["Normal_Tmax"].notna().all():
    fig.add_trace(go.Scatter(x=city["Label"], y=city["Normal_Tmax"], name="Normal max (1991–2020)",
                             mode="lines", line=dict(color="#2980b9", dash="dash")))
fig.update_layout(height=380, margin=dict(t=20, b=10), yaxis=dict(title="°C", range=[15, ymax]),
                  plot_bgcolor="rgba(0,0,0,0)", legend=dict(orientation="h", y=-0.2))
st.plotly_chart(fig, use_container_width=True)

# ── Ward × day heatmap ───────────────────────────────────────────────
st.markdown("### Ward-by-day peak Heat Index")
order = ctx.wards.sort_values("VULN_RANK")["Ward"].tolist()
grid = daily.pivot(index="Ward", columns="Date", values="HI_max").reindex(order)
grid.columns = [c.strftime("%a %d %b") for c in grid.columns]
fig = px.imshow(grid, aspect="auto", color_continuous_scale="YlOrRd", text_auto=".0f",
                zmin=20, zmax=50, labels=dict(color="HI °C"))  # fixed scale: small differences stay small
fig.update_layout(height=max(500, 18 * len(grid)), margin=dict(t=10, l=10))
st.plotly_chart(fig, use_container_width=True)
st.caption("Wards ordered from most to least vulnerable. Open-Meteo grid cells are a few km wide, "
           "so neighbouring wards can share the same values.")

# ── Table ────────────────────────────────────────────────────────────
st.markdown("### City forecast table")
cols = ["Label", "T_max", "Normal_Tmax", "Tmax_Anom", "T_min", "RH_mean", "HI_max", "Hazard", "Driver",
        "Precip_mm", "Wind_max"]
table = city[[c for c in cols if c in city]].rename(columns={
    "Label": "Date", "T_max": "Max °C", "Normal_Tmax": "Normal max °C", "Tmax_Anom": "Above normal °C",
    "T_min": "Min °C", "RH_mean": "Humidity %", "HI_max": "Peak HI °C", "Hazard": "Alert level",
    "Driver": "Triggered by", "Precip_mm": "Rain mm (avg)", "Wind_max": "Wind km/h"})
st.dataframe(table, hide_index=True, use_container_width=True)

with st.expander(icon=":material/info:", label="How alert levels are decided (Karnataka Heat Action Plan 2026)", expanded=True):
    st.markdown(
        """
Each ward and day is rated on three indicators from the **Karnataka State Heat Action Plan 2026** (KSNDMC);
the **worst one sets the level** (Sec 2.4, 5.3):

| Indicator | Yellow | Orange | Red | Plan reference |
|---|---|---|---|---|
| **Heat Index** (feels-like, NWS/IMD equation, hourly) | > 35 °C | > 45 °C | > 55 °C | Sec 2.3.3 |
| **Max temperature above normal** (Mar–Jun; 1991–2020 normal for the date) | +1.5 °C | +3 °C | > +5 °C | Annexure Table 1 |
| **Warm night** (Mar–Jun; min temperature vs 1991–2020 percentiles) | > 90th | > 95th | > 98th | Sec 2.3.5 |

**Persistence (Sec 4.6):** Orange needs High conditions on two consecutive days; one Extreme day is enough for Red.

**Season (Sec 1.7, 3.5):** the plan is operational 1 March – 30 June. Outside it only the Heat Index raises alerts.
Normals are ERA5 1991–2020, shifted to match IMD Bengaluru station normals (ERA5 runs ~1 °C cool).
Official alerts are declared by IMD / KSNDMC; HeatGuard shows where they would bite hardest.
"""
    )

ui.footer()
