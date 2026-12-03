"""Robustness Check — do the priority wards depend on the chosen weights?"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from heatguard import config, robustness, ui
from heatguard.data import load_wards

ctx = ui.get_context()
wards = load_wards()
W = ctx.weights
N = robustness.TOP_N

ui.page_header("🎯 Robustness Check", ctx, "Are the priority wards a result of the data, or of the weights we chose?")

st.markdown(
    f"""
TOPSIS needs weights, and weights are a judgement call. These three standard checks show how much the
**top {N} priority wards** depend on that judgement.
"""
)


@st.cache_data(show_spinner="Running 2,000 weight simulations…")
def run_all(_wards, weights_key: tuple, n: int):
    weights = dict(weights_key)
    ew = robustness.entropy_weights(_wards)
    return (ew, robustness.compare(_wards, weights, ew), robustness.leave_one_out(_wards, weights),
            robustness.monte_carlo(_wards, weights, n, concentration=20),
            robustness.monte_carlo(_wards, weights, n, concentration=None))


ew, cmp, loo, mc_near, mc_any = run_all(wards, tuple(sorted(W.items())), 2000)
labels = {c.column: c.label for c in config.CRITERIA}

# ── 1. Entropy weights ───────────────────────────────────────────────
st.markdown("### 1️⃣ Expert weights vs data-driven (entropy) weights")
st.caption("The entropy method gives more weight to indicators that differ more between wards — no human judgement involved.")
c1, c2 = st.columns([1.4, 1])
with c1:
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Expert (default)", x=[labels[k] for k in W], y=[W[k] * 100 for k in W], marker_color="#e67e22"))
    fig.add_trace(go.Bar(name="Entropy (data-driven)", x=[labels[k] for k in W], y=[ew[k] * 100 for k in W], marker_color="#2980b9"))
    fig.update_layout(barmode="group", height=320, yaxis_title="Weight %", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", y=1.1), margin=dict(t=30))
    st.plotly_chart(fig, use_container_width=True)
with c2:
    st.metric("Rank correlation between the two", f"{cmp['spearman']:.2f}")
    st.metric(f"Top-{N} wards in common", f"{cmp['top_overlap']} / {N}")
    st.caption("Even with completely different weighting logic, most priority wards stay the same.")

# ── 2. Leave one out ─────────────────────────────────────────────────
st.markdown("### 2️⃣ Drop one indicator at a time")
st.caption("If removing an indicator barely changes the ranking, results don't hinge on it.")
st.dataframe(loo.round(3), hide_index=True, use_container_width=True,
             column_config={"Weight": st.column_config.NumberColumn(format="%.2f")})
scst = loo[loo["Indicator removed"] == labels["SCST_Pct"]].iloc[0]
st.info(
    f"**SC/ST population share:** removing it entirely keeps **{int(scst[f'Top-{N} wards unchanged'])} of the top {N}** "
    f"wards unchanged (rank correlation {scst['Rank correlation with baseline']:.3f}; median rank shift "
    f"{scst['Median rank shift']:.0f}). It is used as a Census-based marker of socio-economic marginalisation, "
    "a standard input to social-vulnerability indices — but the priorities do not depend on it."
)

# ── 3. Monte Carlo ───────────────────────────────────────────────────
st.markdown(f"### 3️⃣ 2,000 random weightings — who stays in the top {N}?")
mode = st.radio("Weights drawn", ["Around the expert weights (±)", "From all possible weightings"], horizontal=True)
mc = mc_near if mode.startswith("Around") else mc_any
col = f"% of runs in top {N}"
mc = mc.sort_values([col, "Median rank"], ascending=[False, True])
robust = int((mc[col] >= 90).sum())
likely = int((mc[col] >= 50).sum())
m1, m2 = st.columns(2)
m1.metric(f"Wards in top {N} in ≥ 90 % of runs", robust)
m2.metric(f"Wards in top {N} in ≥ 50 % of runs", likely)
top = mc.head(30)
fig = go.Figure(go.Bar(x=top[col], y=top["Ward"], orientation="h",
                       marker_color=["#b8302a" if v >= 90 else "#e8833a" if v >= 50 else "#f0c75e" for v in top[col]],
                       text=[f"{v:.0f}%" for v in top[col]], textposition="outside"))
fig.update_layout(height=700, yaxis=dict(autorange="reversed"), xaxis=dict(range=[0, 110], title=f"% of runs in top {N}"),
                  plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=10))
st.plotly_chart(fig, use_container_width=True)
st.dataframe(top.round(1), hide_index=True, use_container_width=True)
st.success(f"**Bottom line:** {robust} wards are top-{N} priorities under almost any reasonable weighting — "
           "those are the safest places to act first.")
ui.footer()
