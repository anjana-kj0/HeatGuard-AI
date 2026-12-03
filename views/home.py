"""City Overview — today's ward-level heat risk at a glance."""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from heatguard import config, ui
from heatguard.risk import weak_points

ctx = ui.get_context()
w = ctx.wards
labels = {c.column: c.label for c in config.CRITERIA}

ui.page_header("City Command Center", ctx,
               "Ward-level heat risk for Bengaluru = forecast heat hazard × ward vulnerability")

# ── Status banner ────────────────────────────────────────────────────
n_red = int((w["RISK"] == "RED").sum())
n_orange = int((w["RISK"] == "ORANGE").sum())
n_yellow = int((w["RISK"] == "YELLOW").sum())
worst = w["RISK"].iloc[0]  # wards are sorted worst-first

if worst == "GREEN":
    msg = "No ward needs heat-response action. Continue routine monitoring."
else:
    msg = (f"{n_red} ward(s) at <b>Severe</b>, {n_orange} at <b>High</b>, {n_yellow} on <b>Watch</b>. "
           f"Start with <b>{w['Ward'].iloc[0]}</b>.")
ui.banner(worst, f"<b>Operational level: {ui.risk_text(worst)}</b> — {msg}")

# ── KPIs ─────────────────────────────────────────────────────────────
k1, k2, k3, k4 = st.columns(4)
k1.metric(f"Peak Heat Index ({ctx.city_hazard})", f"{ctx.city_hi:.1f} °C",
          help=config.HAZARD_MEANING[ctx.city_hazard])
k2.metric("Wards at Severe or High risk", f"{n_red + n_orange} / {len(w)}")
k3.metric("Very-high vulnerability wards", int((w["VULN_CLASS"] == "Very High").sum()))
if ctx.scenario == "simulated":
    k4.metric("Hazard source", "Simulated", help="Heatwave rehearsal set in the sidebar")
else:
    k4.metric("Forecast source", "Live" if ctx.forecast["live"] else "Offline", help=ctx.forecast["source"])

from heatguard.hazard import in_heat_season
if not in_heat_season(ctx.now) and ctx.scenario != "simulated":
    st.caption("Outside the Karnataka heat season (1 March – 30 June). As in the State Heat Action Plan, only the "
               "Heat Index can raise an alert now; temperature-anomaly and warm-night checks resume in March. "
               "Use **Simulated heatwave** in the sidebar to rehearse a hot day.")
if ctx.scenario == "live" and not ctx.forecast["live"]:
    st.info("The live forecast could not be reached, so typical conditions for these dates "
            "(ERA5 1991–2026 average) are shown. Use **Simulated heatwave** in the sidebar to rehearse a heat event.")

# ── Risk breakdown + 7-day outlook ───────────────────────────────────
left, right = st.columns([1, 1.6])

with left:
    st.markdown("#### Wards by today's risk")
    counts = w["RISK"].value_counts().reindex(config.HAZARD_LEVELS[::-1], fill_value=0).reset_index()
    counts.columns = ["Risk", "Wards"]
    counts = counts[counts["Wards"] > 0]
    counts["Label"] = counts["Risk"].map(ui.risk_text)
    fig = px.pie(counts, values="Wards", names="Label", hole=0.55, color="Risk",
                 color_discrete_map=config.LEVEL_COLORS)
    fig.update_traces(sort=False, textinfo="value")
    fig.update_layout(height=300, margin=dict(t=10, b=10, l=10, r=10),
                      legend=dict(orientation="h", y=-0.1))
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.markdown("#### 7-day city heat outlook")
    if ctx.scenario == "simulated":
        st.caption("Shows the forecast, not the simulated day.")
    city = ctx.city_daily
    fig = go.Figure()
    for lvl, lo, hi in [("GREEN", 0, 35), ("YELLOW", 35, 45), ("ORANGE", 45, 55), ("RED", 55, 70)]:
        fig.add_hrect(y0=lo, y1=hi, fillcolor=config.LEVEL_COLORS[lvl], opacity=0.10, line_width=0)
    fig.add_trace(go.Bar(x=city["Label"], y=city["HI_max"], name="Peak Heat Index",
                         marker_color=[config.LEVEL_COLORS[h] for h in city["Hazard"]],
                         text=city["HI_max"].round(1), textposition="outside"))
    fig.add_trace(go.Scatter(x=city["Label"], y=city["T_max"], name="Max air temp",
                             mode="lines+markers", line=dict(color="#555", dash="dot")))
    ymax = max(40, city["HI_max"].max() + 6)
    fig.update_layout(height=300, margin=dict(t=10, b=10), yaxis=dict(title="°C", range=[15, ymax]),
                      legend=dict(orientation="h", y=-0.2), plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)

# ── Priority wards ───────────────────────────────────────────────────
st.markdown("#### Top 10 wards to act on")
top = w.head(10)
rows = []
for _, r in top.iterrows():
    rows.append(
        f"<tr><td>{r['Ward']}</td><td>{r['Zone']}</td>"
        f"<td>{ui.badge(r['RISK'], ui.risk_text(r['RISK']))}</td>"
        f"<td>{r['HI_max']:.1f} °C</td>"
        f"<td>{ui.badge(r['VULN_CLASS'])} #{r['VULN_RANK']}</td></tr>"
    )
st.markdown(
    "<table class='hg-table'><tr><th>Ward</th><th>Zone</th><th>Today's risk</th>"
    "<th>Peak HI</th><th>Vulnerability (rank)</th></tr>" + "".join(rows) + "</table>",
    unsafe_allow_html=True,
)

# ── Situation summary (generated from the data, not hard-coded) ──────
st.markdown("#### Situation summary")
hot_days = ctx.city_daily[ctx.city_daily["Hazard"] != "GREEN"]
drivers = w.head(5)
lines = [
    f"- City peak Heat Index for {ctx.day_label}: **{ctx.city_hi:.1f} °C** "
    f"({ctx.city_hazard} — {config.HAZARD_MEANING[ctx.city_hazard].lower()}).",
    f"- Over the next 7 days, **{len(hot_days)}** day(s) reach Yellow or above in the forecast."
    if ctx.forecast["live"] else
    "- Live 7-day forecast unavailable; outlook above shows typical conditions for these dates.",
    "- Most vulnerable wards: " + "; ".join(
        f"**{r['Ward']}** ({', '.join(labels[c].lower() for c in weak_points(r, w)) or 'several factors'})"
        for _, r in w.sort_values("VULN_RANK").head(3).iterrows()) + ".",
]
if worst in ("RED", "ORANGE"):
    lines.append(f"- Deploy cooling centres and water tankers first to: **{', '.join(drivers['Ward'])}**. "
                 "See **Action Plan** for ward-specific steps.")
st.markdown("\n".join(lines))

ui.footer()
