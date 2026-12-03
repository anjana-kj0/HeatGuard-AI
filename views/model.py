"""Heat Model (ML) — what explains each ward's surface temperature?"""
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from heatguard import ui

ctx = ui.get_context()
rep = ctx.model
pred = rep.predictions

ui.page_header("Heat Model — machine learning", ctx,
               "Predicting each ward's summer surface temperature from tree canopy, land cover and density")

st.markdown(
    """
**Why this model exists:** to answer *"if we plant trees in a ward, how much cooler does it get in summer?"*
The policy simulator on **Risk Map** and the what-if on **Explain a Ward** use this model's prediction instead of a guessed number.
"""
)

best = rep.scores.iloc[0]
sim = rep.scores[rep.scores["Model"] == rep.sim_name].iloc[0]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Wards", len(pred))
k2.metric("Simulation model error (MAE)", f"{sim['MAE (°C)']:.2f} °C",
          f"{(sim['MAE (°C)'] - rep.baseline_mae) / rep.baseline_mae:+.0%} vs. guessing the mean", delta_color="inverse")
k3.metric("Variance explained (R²)", f"{sim['R²']:.2f}")
k4.metric("+10 pp tree canopy", f"{rep.green_effect_per_10pp:+.2f} °C", "median ward", delta_color="off")

# ── Model comparison ─────────────────────────────────────────────────
st.markdown("### Model comparison — spatial cross-validation")
st.caption("Wards are split into 8 geographic clusters; each cluster is predicted by a model trained on the other "
           "seven. This tests the model on parts of the city it has never seen.")
st.dataframe(rep.scores.assign(**{"Used for simulations": rep.scores["Model"] == rep.sim_name}).round(3),
             hide_index=True, use_container_width=True)
if rep.best_name != rep.sim_name:
    st.info(f"**{rep.best_name}** is the most accurate, but it can't guarantee that more green cover never makes a "
            f"ward hotter, so simulations use **{rep.sim_name}**, which gives physically sensible answers "
            "(more trees → cooler).")
else:
    st.success(f"**{rep.sim_name}** is both the most accurate model and safe for what-if analysis "
               "(its tree-canopy and green-cover effects are cooling). A simple, explainable model wins here.")

# ── Predicted vs observed ────────────────────────────────────────────
left, right = st.columns(2)
with left:
    st.markdown("### Predicted vs observed")
    fig = px.scatter(pred, x="Observed", y="Predicted", color="Zone", hover_name="Ward",
                     labels={"Observed": "Observed surface temp (°C)", "Predicted": "Predicted, out-of-fold (°C)"})
    lo, hi = pred[["Observed", "Predicted"]].min().min() - 0.2, pred[["Observed", "Predicted"]].max().max() + 0.2
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(color="#888", dash="dash"),
                             name="Perfect prediction"))
    fig.update_layout(height=420, plot_bgcolor="rgba(0,0,0,0)", legend=dict(font=dict(size=10)))
    st.plotly_chart(fig, use_container_width=True)

with right:
    st.markdown("### What the model relies on")
    fig = go.Figure(go.Bar(x=rep.importance["Importance"], y=rep.importance["Feature"], orientation="h",
                           error_x=dict(array=rep.importance["Std"]), marker_color="#e67e22"))
    fig.update_layout(height=420, yaxis=dict(autorange="reversed"), plot_bgcolor="rgba(0,0,0,0)",
                      xaxis_title="Permutation importance (drop in R² when shuffled)")
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"**{rep.importance.iloc[0]['Feature']}** matters most for summer surface temperature.")

# ── Residuals: unexplained hotspots ─────────────────────────────────
st.markdown("### Unexplained hotspots — hotter than their land cover predicts")
st.caption("Large positive residuals point to heat sources the features don't capture — industry, large paved areas, "
           "roofing material — and are good candidates for field inspection.")
hot = pred.sort_values("Residual", ascending=False).head(10)
st.dataframe(hot.rename(columns={"Observed": "Observed °C", "Predicted": "Predicted °C",
                                 "Residual": "Hotter than expected by °C"}).round(2),
             hide_index=True, use_container_width=True)

with st.expander(icon=":material/info:", label="Data, method and limits"):
    st.markdown(
        """
- **Target:** Landsat 8/9 daytime land surface temperature, March–May median 2022–26 (30 m pixels, ~10:40 IST), ward mean.
- **Features:** tree canopy % (Meta/WRI ~1 m canopy-height map), green and built-up % (Sentinel-2 Dynamic World),
  log population density (Census 2011), ward centroid latitude/longitude.
- **Models:** linear regressions, random forest, and gradient boosting with monotonic constraints (scikit-learn).
- **Simulations** change only the land-cover features and add the predicted *change* to each ward's observed
  temperature, so ward-specific effects the model doesn't capture are kept.
- **Limits:** surface temperature is not air temperature (air-temperature effects of trees are smaller).
  The model shows association across wards, not a controlled experiment; it explains about 40 % of the
  variation, so roofing material, industry and paving explain much of the rest (see unexplained hotspots).
"""
    )
ui.footer()
