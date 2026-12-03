"""Action Plan — ward-specific, time-bound actions for today's risk level."""
import pandas as pd
import streamlit as st

from heatguard import config, ui
from heatguard.risk import TIME_ORDER, ward_actions, weak_points

ctx = ui.get_context()
w = ctx.wards

ui.page_header("Heat Action Plan", ctx,
               "Who does what, and when — generated from each ward's risk level and weak points")

levels = st.multiselect(
    "Show wards at risk level", config.HAZARD_LEVELS[::-1],
    default=[l for l in ["RED", "ORANGE", "YELLOW"] if l in set(w["RISK"])] or ["GREEN"],
    format_func=ui.risk_text,
)
selected = w[w["RISK"].isin(levels)]

if selected.empty:
    st.success("No wards at the selected risk levels. Try **Simulated heatwave** in the sidebar "
               "to rehearse the response for a hot day.")
    st.stop()

labels = {c.column: c.label for c in config.CRITERIA}

# ── Full plan (for download and agency view) ─────────────────────────
plan_rows = []
for _, r in selected.iterrows():
    for when, agency, action, ref in ward_actions(r, w):
        plan_rows.append({"Ward": r["Ward"], "Zone": r["Zone"], "Risk": r["RISK"],
                          "When": when, "Department": agency, "Action": action, "Karnataka HAP ref.": ref})
plan = pd.DataFrame(plan_rows)

c1, c2, c3 = st.columns(3)
c1.metric("Wards in plan", len(selected))
c2.metric("Actions", len(plan))
c3.metric("Departments involved", plan["Department"].nunique())
st.download_button("Download full action plan (CSV)", plan.to_csv(index=False).encode(),
                   "heatguard_action_plan.csv", "text/csv", icon=":material/download:")

tab_ward, tab_agency, tab_time = st.tabs(["By ward", "By department", "By time window"])

with tab_ward:
    for _, r in selected.head(25).iterrows():
        weak = ", ".join(labels[c] for c in weak_points(r, w)) or "none stand out"
        title = f"{r['Ward']} — {ui.risk_text(r['RISK'])} · peak HI {r['HI_max']:.1f} °C · vulnerability #{r['VULN_RANK']}"
        with st.expander(title, expanded=False):
            st.markdown(f"{ui.badge(r['RISK'], ui.risk_text(r['RISK']))} &nbsp; "
                        f"Hazard {ui.badge(r['HAZARD'])} × Vulnerability {ui.badge(r['VULN_CLASS'])} "
                        f"&nbsp; · &nbsp; Weak points: **{weak}**", unsafe_allow_html=True)
            acts = plan[plan["Ward"] == r["Ward"]][["When", "Department", "Action", "Karnataka HAP ref."]]
            st.dataframe(acts, hide_index=True, use_container_width=True)
    if len(selected) > 25:
        st.caption(f"Showing the 25 highest-priority wards of {len(selected)}. The download has all of them.")

with tab_agency:
    for agency, grp in plan.groupby("Department"):
        with st.expander(f"{agency} — {grp['Ward'].nunique()} wards, {len(grp)} actions"):
            summary = grp.groupby(["When", "Action"])["Ward"].apply(lambda s: ", ".join(s)).reset_index()
            summary["When"] = pd.Categorical(summary["When"], TIME_ORDER, ordered=True)
            st.dataframe(summary.sort_values("When").rename(columns={"Ward": "Wards"}),
                         hide_index=True, use_container_width=True)

with tab_time:
    for when in TIME_ORDER:
        grp = plan[plan["When"] == when]
        if grp.empty:
            continue
        st.markdown(f"**{when}**")
        summary = grp.groupby(["Department", "Action"])["Ward"].nunique().reset_index(name="Wards")
        st.dataframe(summary, hide_index=True, use_container_width=True)

st.caption("Actions follow the Karnataka State Heat Action Plan 2026 (KSNDMC) — Quick Action Matrix (Sec 5.5) and "
           "department SOPs in its annexures — with ward-specific additions based on each ward's weak points. "
           "Official alerts come from IMD / KSNDMC; this tool supports, not replaces, the declared alert.")
ui.footer()
