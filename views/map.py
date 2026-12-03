"""Risk Map — ward polygons coloured by risk, with a policy-intervention simulator."""
import copy

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

from heatguard import config, ui
from heatguard.data import load_geojson, load_wards
from heatguard.model import plant_trees
from heatguard.risk import combined_risk, rescore, vulnerability_class

ctx = ui.get_context()
w = ctx.wards.copy()

ui.page_header("City Heat-Risk Map", ctx, "198 BBMP wards coloured by risk · simulate tree-planting and cool-roof programmes")


def hex_to_rgb(h: str, alpha: int = 190) -> list[int]:
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [alpha]


RAMP = [(0.0, "#ffffb2"), (0.33, "#fecc5c"), (0.66, "#fd8d3c"), (1.0, "#bd0026")]


def ramp_color(x: float) -> list[int]:
    x = float(np.clip(x, 0, 1))
    for (x0, c0), (x1, c1) in zip(RAMP, RAMP[1:]):
        if x <= x1:
            t = (x - x0) / (x1 - x0)
            a, b = np.array(hex_to_rgb(c0)), np.array(hex_to_rgb(c1))
            return [int(v) for v in a + (b - a) * t]
    return hex_to_rgb(RAMP[-1][1])


# ── Controls ─────────────────────────────────────────────────────────
c1, c2 = st.columns([1, 1])
color_by = c1.radio("Colour wards by", ["Today's heat risk", "Vulnerability score", "Forecast peak Heat Index"],
                    horizontal=True)
basemap = c2.radio("Basemap", ["Light", "Dark", "Streets"], horizontal=True)

with st.expander(icon=":material/science:", label="Policy simulation — what if we invest in these wards?", expanded=True):
    s1, s2, s3 = st.columns(3)
    green_pts = s1.slider("Plant trees: add tree canopy (percentage points of ward area)", 0, 30, 0,
                          help="Summer surface-temperature change is predicted by the ML model (see Heat Model page).")
    roof_pts = s2.slider("Replace heat-trapping roofs with cool roofs (percentage points of households)", 0, 30, 0)
    scope = s3.selectbox("Apply to", ["Very High + High vulnerability wards", "All wards", "Top 20 wards only"])

simulating = green_pts > 0 or roof_pts > 0
if simulating:
    base = load_wards().set_index("Ward").loc[w["Ward"]].reset_index()
    if scope == "All wards":
        mask = np.ones(len(w), dtype=bool)
    elif scope == "Top 20 wards only":
        mask = (w["VULN_RANK"] <= 20).values
    else:
        mask = w["VULN_CLASS"].isin(["Very High", "High"]).values
    sim = plant_trees(ctx.model, base, mask, green_pts) if green_pts else base.copy()
    sim.loc[mask, "Heat_Roof_Pct"] = (sim.loc[mask, "Heat_Roof_Pct"] - roof_pts).clip(lower=0)
    w["SIM_LST"] = sim["LST_Day_C"].values
    w["SIM_SCORE"] = rescore(sim, ctx.topsis.reference, ctx.weights)
    w["SIM_CLASS"] = w["SIM_SCORE"].apply(vulnerability_class)
    w["SIM_RISK"] = [combined_risk(h, v) for h, v in zip(w["HAZARD"], w["SIM_CLASS"])]

    order = {lvl: i for i, lvl in enumerate(config.VULN_CLASSES)}
    moved = int((w["SIM_CLASS"].map(order) < w["VULN_CLASS"].map(order)).sum())
    risk_order = {lvl: i for i, lvl in enumerate(config.HAZARD_LEVELS)}
    risk_down = int((w["SIM_RISK"].map(risk_order) < w["RISK"].map(risk_order)).sum())
    change = (w.loc[mask, "SIM_SCORE"].mean() - w.loc[mask, "VULN_SCORE"].mean()) / w.loc[mask, "VULN_SCORE"].mean()
    d_lst = (w.loc[mask, "SIM_LST"] - w.loc[mask, "LST_Day_C"]).mean()

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Avg vulnerability (targeted wards)", f"{w.loc[mask, 'SIM_SCORE'].mean():.3f}",
              f"{change:+.1%}", delta_color="inverse")
    r2.metric("Avg summer surface temp change (ML)", f"{d_lst:+.2f} °C", delta_color="off")
    r3.metric("Wards moving to a lower vulnerability class", moved)
    r4.metric(f"Wards with lower risk for {ctx.day_label}", risk_down)
    st.caption("Simulated wards are scored against the baseline best/worst profiles, so improvements are "
               "measured in absolute terms. Gains beyond the best observed ward are not extrapolated.")
    score_col, class_col, risk_col = "SIM_SCORE", "SIM_CLASS", "SIM_RISK"
else:
    score_col, class_col, risk_col = "VULN_SCORE", "VULN_CLASS", "RISK"

# ── Build layer ──────────────────────────────────────────────────────
hi_min, hi_max = w["HI_max"].min(), w["HI_max"].max()
w = w.set_index("Ward")


def color_for(ward: str) -> list[int]:
    r = w.loc[ward]
    if color_by == "Today's heat risk":
        return hex_to_rgb(config.LEVEL_COLORS[r[risk_col]])
    if color_by == "Vulnerability score":
        return ramp_color(r[score_col])
    span = (hi_max - hi_min) or 1
    return ramp_color((r["HI_max"] - hi_min) / span)


geo = load_geojson()
if geo is not None:
    geo = copy.deepcopy(geo)
    for feat in geo["features"]:
        p = feat["properties"]
        name = p.get("Ward_Name")
        if name not in w.index:
            p["fill"] = [180, 180, 180, 120]
            continue
        r = w.loc[name]
        p.update({
            "fill": color_for(name),
            "rank": int(r["VULN_RANK"]),
            "score": f"{r[score_col]:.3f}",
            "vuln": r[class_col],
            "risk": ui.risk_text(r[risk_col]),
            "hi": f"{r['HI_max']:.1f}",
            "lst": f"{r['LST_Day_C']:.1f}",
        })
    layer = pdk.Layer("GeoJsonLayer", data=geo, filled=True, stroked=True, opacity=0.75,
                      get_fill_color="properties.fill", get_line_color=[255, 255, 255, 200],
                      line_width_min_pixels=1, pickable=True, auto_highlight=True)
    tooltip_html = ("<b>{Ward_Name}</b> ({Zone})<br/>Today's risk: {risk}<br/>"
                    "Vulnerability: {vuln} · score {score} · rank #{rank}<br/>Peak Heat Index: {hi} °C · summer surface {lst} °C")
else:  # no boundaries file → points at ward centroids
    pts = w.reset_index()
    pts["fill"] = [color_for(x) for x in pts["Ward"]]
    pts["score"] = pts[score_col].round(3)
    layer = pdk.Layer("ScatterplotLayer", data=pts, get_position="[lon, lat]", get_radius=700,
                      get_fill_color="fill", pickable=True)
    tooltip_html = "<b>{Ward}</b><br/>Score: {score}"

styles = {"Light": "light", "Dark": "dark", "Streets": "road"}  # free CARTO basemaps, no token needed
deck = pdk.Deck(
    map_provider="carto",
    layers=[layer],
    initial_view_state=pdk.ViewState(latitude=w["lat"].mean(), longitude=w["lon"].mean(), zoom=10.2),
    map_style=styles[basemap],
    tooltip={"html": tooltip_html, "style": {"fontSize": "13px"}},
)
st.pydeck_chart(deck, use_container_width=True, height=560)

# ── Legend ───────────────────────────────────────────────────────────
if color_by == "Today's heat risk":
    st.markdown(" ".join(ui.badge(l, ui.risk_text(l)) for l in config.HAZARD_LEVELS[::-1]),
                unsafe_allow_html=True)
elif color_by == "Vulnerability score":
    st.caption("Light yellow = score 0 (safest profile) → dark red = score 1 (most vulnerable profile)")
else:
    st.caption(f"Light yellow = {hi_min:.1f} °C → dark red = {hi_max:.1f} °C (peak Heat Index, {ctx.day_label})")

if simulating:
    st.markdown("#### Biggest improvements")
    w = w.reset_index()
    w["Change"] = w["SIM_SCORE"] - w["VULN_SCORE"]
    w["LST change °C"] = w["SIM_LST"] - w["LST_Day_C"]
    best = w.sort_values("Change").head(10)[["Ward", "VULN_SCORE", "SIM_SCORE", "Change", "LST change °C",
                                             "VULN_CLASS", "SIM_CLASS"]]
    st.dataframe(best.rename(columns={"VULN_SCORE": "Before", "SIM_SCORE": "After",
                                      "VULN_CLASS": "Class before", "SIM_CLASS": "Class after"}).round(3),
                 hide_index=True, use_container_width=True)

ui.footer()
