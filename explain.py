"""Explain a Ward — why a ward is ranked where it is, and what would change it."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from heatguard import config, ui
from heatguard.data import load_wards
from heatguard.model import plant_trees
from heatguard.risk import combined_risk, rescore, vulnerability_class
from heatguard.topsis import contributions

ctx = ui.get_context()
w = ctx.wards
base = load_wards()  # same row order as ctx.topsis

ui.page_header("🧠 Explain a Ward", ctx, "Transparent breakdown of the TOPSIS score and what-if analysis")

ward = st.selectbox("Ward", w.sort_values("VULN_RANK")["Ward"], key="explain_ward")
row = w[w["Ward"] == ward].iloc[0]
i = base.index[base["Ward"] == ward][0]

# ── Summary ──────────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("Vulnerability score", f"{row['VULN_SCORE']:.3f}")
c2.metric("Vulnerability rank", f"#{row['VULN_RANK']} of {len(w)}")
c3.metric("Peak Heat Index", f"{row['HI_max']:.1f} °C")
c4.metric("Today's risk", ui.risk_text(row["RISK"]))

# ── Risk matrix ──────────────────────────────────────────────────────
st.markdown("### 1️⃣ How today's risk is decided")
st.markdown(f"**Hazard** {ui.badge(row['HAZARD'])} (forecast heat) × **Vulnerability** "
            f"{ui.badge(row['VULN_CLASS'])} (who gets hurt) → **Risk** "
            f"{ui.badge(row['RISK'], ui.risk_text(row['RISK']))}", unsafe_allow_html=True)
cells = []
for h_i, hz in enumerate(config.HAZARD_LEVELS[::-1]):
    tds = []
    for vc in config.VULN_CLASSES:
        lvl = combined_risk(hz, vc)
        here = hz == row["HAZARD"] and vc == row["VULN_CLASS"]
        style = f"background:{config.LEVEL_COLORS[lvl]};color:{'#222' if lvl == 'YELLOW' else '#fff'};" \
                f"text-align:center;padding:6px;{'outline:4px solid #1a1a2e;font-weight:700' if here else 'opacity:0.75'}"
        tds.append(f"<td style='{style}'>{'● ' if here else ''}{config.RISK_LABELS[lvl]}</td>")
    cells.append(f"<tr><th style='text-align:right;padding-right:8px'>{hz}</th>{''.join(tds)}</tr>")
st.markdown(
    "<table><tr><th>Hazard ↓ / Vulnerability →</th>" + "".join(f"<th>{v}</th>" for v in config.VULN_CLASSES)
    + "</tr>" + "".join(cells) + "</table>", unsafe_allow_html=True)

# ── Contributions ────────────────────────────────────────────────────
st.markdown("### 2️⃣ What drives this ward's vulnerability")
st.caption("TOPSIS measures how far a ward is from the safest observed profile. The bars show how much "
           "of that distance each factor accounts for (they add to 100 %).")
share = contributions(ctx.topsis)[i]
labels = [c.label for c in config.CRITERIA]
fig = go.Figure(go.Bar(x=share * 100, y=labels, orientation="h",
                       marker_color=["#d63031", "#6c3483", "#e67e22", "#7f8c8d", "#2e9e5b", "#2980b9"],
                       text=[f"{s:.0%}" for s in share], textposition="outside"))
fig.update_layout(height=280, xaxis=dict(title="% of distance from safest profile", range=[0, 110]),
                  yaxis=dict(autorange="reversed"), plot_bgcolor="rgba(0,0,0,0)", margin=dict(t=10))
st.plotly_chart(fig, use_container_width=True)

rows = []
for c in config.CRITERIA:
    val = row[c.column]
    pct = (base[c.column] <= val).mean() if c.direction > 0 else (base[c.column] >= val).mean()
    best = base[c.column].min() if c.direction > 0 else base[c.column].max()
    rows.append({"Factor": c.label, "This ward": val, "City median": base[c.column].median(),
                 "Best ward": best, "Unit": c.unit,
                 "Worse than % of wards": round(pct * 100)})
st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True,
             column_config={"Worse than % of wards": st.column_config.ProgressColumn(
                 min_value=0, max_value=100, format="%d%%")})
# ── Counterfactual ───────────────────────────────────────────────────
st.markdown("### 3️⃣ What if? — counterfactual simulation")
st.caption("Change this ward only; all other wards stay as they are.")
s1, s2 = st.columns(2)
g = s1.slider("🌳 Plant trees: tree canopy (+ pts of ward area)", 0, 40, 10, key="cf_green",
              help="The ML model predicts the resulting change in summer surface temperature.")
roof = s2.slider("🏠 Replace heat-trapping roofs with cool roofs (− pts of households)", 0, 40, 0, key="cf_roof")

mask = (base["Ward"] == ward).values
sim = plant_trees(ctx.model, base, mask, g) if g else base.copy()
sim.loc[i, "Heat_Roof_Pct"] = max(0.0, sim.loc[i, "Heat_Roof_Pct"] - roof)
d_lst = float(sim.loc[i, "LST_Day_C"] - base.loc[i, "LST_Day_C"])
new_scores = rescore(sim, ctx.topsis.reference, ctx.weights)
new_score = float(new_scores[i])
new_rank = int((new_scores > new_score).sum() + 1)
new_class = vulnerability_class(new_score)
new_risk = combined_risk(row["HAZARD"], new_class)

r0, r1, r2, r3, r4 = st.columns(5)
r0.metric("Summer surface temp (ML)", f"{sim.loc[i, 'LST_Day_C']:.2f} °C", f"{d_lst:+.2f} °C", delta_color="inverse")
r1.metric("New vulnerability score", f"{new_score:.3f}", f"{new_score - row['VULN_SCORE']:+.3f}",
          delta_color="inverse")
r2.metric("New rank", f"#{new_rank}", f"{row['VULN_RANK'] - new_rank:+d} places" if new_rank != row["VULN_RANK"] else "no change",
          delta_color="normal")
r3.metric("New class", new_class, None if new_class == row["VULN_CLASS"] else f"was {row['VULN_CLASS']}",
          delta_color="off")
r4.metric(f"Risk for {ctx.day_label}", config.RISK_LABELS[new_risk],
          None if new_risk == row["RISK"] else f"was {config.RISK_LABELS[row['RISK']]}", delta_color="off")

if g or roof:
    st.info(
        f"For **{ward}**, these interventions would lower the vulnerability score by "
        f"**{(row['VULN_SCORE'] - new_score) / row['VULN_SCORE']:.0%}**"
        + (f" and move it from **{row['VULN_CLASS']}** to **{new_class}** vulnerability." if new_class != row["VULN_CLASS"]
           else ", but not enough to change its vulnerability class.")
    )

ui.footer()
