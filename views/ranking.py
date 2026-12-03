"""Vulnerability Ranking — TOPSIS ranking of wards, with adjustable criteria weights."""
import plotly.graph_objects as go
import streamlit as st

from heatguard import config, ui

ctx = ui.get_context()
w = ctx.wards.sort_values("VULN_RANK")

ui.page_header("Ward Vulnerability Ranking", ctx,
               "Which wards suffer most when heat arrives? TOPSIS multi-criteria ranking")


# ── Weights (callback so the whole app re-scores before the next run) ─
def _sync_weights():
    st.session_state["weights"] = {
        c.column: st.session_state[f"w_{c.column}"] / 100 for c in config.CRITERIA
    }


def _reset_weights():
    st.session_state["weights"] = dict(config.DEFAULT_WEIGHTS)
    for c in config.CRITERIA:
        st.session_state[f"w_{c.column}"] = int(round(c.weight * 100))


with st.expander(icon=":material/tune:", label="Criteria weights (affects every page)", expanded=False):
    st.caption("Weights are rescaled to sum to 100 %. Change them to test how robust the ranking is — "
               "or see **Robustness Check** for entropy weights and 2,000 random weightings.")
    cols = st.columns(len(config.CRITERIA))
    for col, c in zip(cols, config.CRITERIA):
        st.session_state.setdefault(f"w_{c.column}", int(round(ctx.weights[c.column] * 100)))
        arrow = "↑ worse" if c.direction > 0 else "↓ worse"
        col.slider(f"{c.label} ({arrow})", 0, 60, key=f"w_{c.column}", on_change=_sync_weights)
    total = sum(ctx.weights.values())
    st.write(" · ".join(f"**{c.label}** {ctx.weights[c.column] / total:.0%}" for c in config.CRITERIA))
    st.button("Reset to default weights", on_click=_reset_weights)

# ── Filters ──────────────────────────────────────────────────────────
f1, f2, f3 = st.columns([1.2, 1.2, 1])
zones = f1.multiselect("Zone", sorted(w["Zone"].unique()))
classes = f2.multiselect("Vulnerability class", config.VULN_CLASSES[::-1])
search = f3.text_input("Search ward")

view = w
if zones:
    view = view[view["Zone"].isin(zones)]
if classes:
    view = view[view["VULN_CLASS"].isin(classes)]
if search:
    view = view[view["Ward"].str.contains(search, case=False, na=False)]

m1, m2, m3, m4 = st.columns(4)
m1.metric("Wards shown", len(view))
for col, cls in zip([m2, m3, m4], ["Very High", "High", "Moderate"]):
    col.metric(f"{cls} vulnerability", int((view["VULN_CLASS"] == cls).sum()))

if view.empty:
    st.info("No wards match these filters.")
    st.stop()

# ── Chart ────────────────────────────────────────────────────────────
st.markdown("### Vulnerability score (0 = safest profile, 1 = most vulnerable profile)")
top_n = st.slider("Show top N wards", 10, len(view), min(30, len(view)), step=5) if len(view) > 10 else len(view)
chart = view.nsmallest(top_n, "VULN_RANK").sort_values("VULN_SCORE")  # ascending → highest drawn at the top
fig = go.Figure(go.Bar(
    x=chart["VULN_SCORE"], y=chart["Ward"], orientation="h",
    marker_color=chart["VULN_CLASS"].map(config.VULN_COLORS),
    text=chart["VULN_SCORE"].round(3), textposition="outside",
    customdata=chart[["VULN_CLASS", "VULN_RANK", "Zone"]],
    hovertemplate="<b>%{y}</b><br>Score %{x:.3f}<br>%{customdata[0]} · rank #%{customdata[1]} · %{customdata[2]}<extra></extra>",
))
fig.update_layout(height=max(320, 22 * len(chart)), plot_bgcolor="rgba(0,0,0,0)",
                  xaxis=dict(range=[0, 1.08], title="Vulnerability score"), margin=dict(t=10))
st.markdown(" ".join(ui.badge(c) for c in config.VULN_CLASSES[::-1]), unsafe_allow_html=True)
st.plotly_chart(fig, use_container_width=True)

# ── Table ────────────────────────────────────────────────────────────
st.markdown("### Ward indicators")
cols = ["VULN_RANK", "Ward", "Zone", "VULN_SCORE", "VULN_CLASS", "RISK"] + [c.column for c in config.CRITERIA]
table = view[cols].rename(columns={
    "VULN_RANK": "Rank", "VULN_SCORE": "Score", "VULN_CLASS": "Vulnerability", "RISK": "Today's risk",
    **{c.column: f"{c.label} ({c.unit})" for c in config.CRITERIA},
})
st.dataframe(table, hide_index=True, use_container_width=True,
             column_config={"Score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f")})
st.download_button("Download ranking (CSV)", table.to_csv(index=False).encode(),
                   "heatguard_ward_ranking.csv", "text/csv", icon=":material/download:")

st.caption("All indicators are measured public data (Census 2011, MODIS, Sentinel-2) — see Method & Data. "
           "Vulnerability is static; today's risk also depends on the forecast.")
ui.footer()
