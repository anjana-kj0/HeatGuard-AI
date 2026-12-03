"""Method & Data — how HeatGuard AI works, its data, and its limits."""
import pandas as pd
import streamlit as st

from heatguard import config, ui

ctx = ui.get_context()
ui.page_header("📘 Method & Data", ctx)

st.markdown(
    """
### Problem
Rising temperatures and frequent heatwaves threaten health, especially in dense, low-green neighbourhoods with
poor housing. City-wide forecasts don't say **which wards** need help first. HeatGuard AI analyses weather and
ward-level environmental and census data for all **198 BBMP wards**, identifies vulnerable wards, and turns this
into ward-level heat-risk information and action plans.

### The core idea
> **Heat risk = Hazard × Vulnerability**

| Part | Question | How it's measured |
|---|---|---|
| **Hazard** | How hot will it *feel*? | Forecast Heat Index per ward → IMD colour code |
| **Vulnerability** | Who gets hurt most when it's hot? | TOPSIS score from five measured ward indicators |
| **Risk** | Where should we act first today? | Risk matrix combining the two |
| **What-if** | What would greening or cool roofs change? | ML surface-temperature model + TOPSIS re-scoring |
"""
)

st.markdown("### 1. Hazard — Karnataka Heat Action Plan rules")
st.markdown(
    """
- Hourly temperature and humidity from the Open-Meteo forecast for each ward (ward centroids snapped to a
  ~5 km grid; in practice the forecast model's cells over Bengaluru are coarser still).
- Three indicators from the **Karnataka State Heat Action Plan 2026** (KSNDMC); the worst one sets the level:

| Indicator | Yellow | Orange | Red | Plan ref. |
|---|---|---|---|---|
| Heat Index (NWS/IMD equation, highest hourly value) | > 35 °C | > 45 °C | > 55 °C | Sec 2.3.3 |
| Max temperature above the 1991–2020 normal for the date | +1.5 °C | +3 °C | > +5 °C | Annex Table 1 |
| Warm night: min temperature vs 1991–2020 percentiles | > P90 | > P95 | > P98 | Sec 2.3.5 |

- **Persistence:** Orange needs High on two consecutive days; one Extreme day is enough for Red (Sec 4.6).
- **Season:** the plan is operational 1 March – 30 June (Sec 1.7, 3.5); outside it only the Heat Index raises alerts.
- Normals and percentiles come from 35 years of ERA5 daily data (±7-day window around each date), shifted month by
  month to the IMD Bengaluru 1991–2020 station normals, because ERA5 runs about 1 °C cooler than the city.
- If the forecast API is unreachable, the app falls back to typical conditions for those dates and says so.
"""
)

st.markdown("### 2. Vulnerability — TOPSIS")
st.dataframe(pd.DataFrame([{
    "Indicator": c.label, "Unit": c.unit, "Default weight": f"{c.weight:.0%}",
    "Effect": "higher = more vulnerable" if c.direction > 0 else "higher = less vulnerable",
    "Why it matters": {
        "LST_Day_C": "Hot surfaces in summer heat the air people breathe and the walls of homes",
        "LST_Night_C": "Neighbourhoods that stay hot at night stop the body recovering (urban heat island)",
        "Pop_Density": "More people exposed per km²; less space and shade",
        "Heat_Roof_Pct": "Tin / asbestos / plastic roofs make indoor temperatures soar",
        "Canopy_Pct": "Trees cool by shade and evaporation",
        "SCST_Pct": "Proxy for socio-economic marginalisation and lower adaptive capacity",
    }[c.column],
} for c in config.CRITERIA]), hide_index=True, use_container_width=True)
t = config.VULN_THRESHOLDS
st.markdown(
    f"""
**Steps:** (1) min–max scale each indicator to 0–1 (vector normalisation was rejected because it silently
removes the influence of temperature, which has a large offset and small spread), (2) apply weights, (3) find the *most-vulnerable* and
*least-vulnerable* profiles, (4) score = distance to least-vulnerable ÷ (sum of both distances).
Score 1 = most vulnerable profile, 0 = safest.

Classes (fixed cut-offs ≈ top 10 % / next 10 % / next 20 % of wards at default weights):
**Very High** ≥ {t['Very High']} · **High** ≥ {t['High']} · **Moderate** ≥ {t['Moderate']} · **Low** below.

**Simulations** score modified wards against the *baseline* reference profiles, so an improvement shows up as a
real drop in score instead of being cancelled out by TOPSIS's relative nature.
"""
)

st.markdown("### 3. Risk matrix")
matrix = pd.DataFrame(
    [[config.RISK_LABELS[x] for x in row] for row in config.RISK_MATRIX],
    index=[f"Hazard {h}" for h in config.HAZARD_LEVELS], columns=config.VULN_CLASSES,
)
st.dataframe(matrix, use_container_width=True)

st.markdown("### 4. Machine learning — summer surface-temperature model")
st.markdown(
    f"""
Predicts each ward's Landsat summer surface temperature from tree canopy, green and built-up cover, density and
location. Five models are compared with **spatial cross-validation**; only models that can never say "more trees →
hotter" are used for what-ifs. Current simulation model: **{ctx.model.sim_name}**
(+10 pp tree canopy ≈ {ctx.model.green_effect_per_10pp:+.2f} °C). Details on **Heat Model (ML)**.

### 5. Robustness
Entropy (data-driven) weights, leave-one-indicator-out and 2,000 random weightings show which priority wards
hold regardless of the weights. See **Robustness Check**.
"""
)

st.markdown(
    """
### Data (all public, measured)
| Indicator | Source | Year | Licence |
|---|---|---|---|
| Ward boundaries (198) | BBMP 2010 delimitation, via [DataMeet](https://github.com/datameet/Municipal_Spatial_Data) | 2010 | CC BY-SA 2.5 IN |
| Population, SC/ST, roof material | Census of India 2011 (ward PCA and Houselisting), via [OpenCity](https://data.opencity.in/dataset/bengaluru-census-2011) | 2011 | Government open data |
| Summer daytime surface temp | Landsat 8/9, Mar–May median 2022–26, 30 m (USGS), via the [urban-heat-bengaluru](https://github.com/amanbagrecha/urban-heat-bengaluru) data pack | 2022–26 | Public domain |
| Night surface temp | NASA MODIS Terra+Aqua night LST, same data pack | 2022–26 | Public domain |
| Tree canopy | Meta / WRI global canopy height (~1 m), same data pack | ~2018–20 | CC BY 4.0 |
| Green / built-up cover, all-season LST | Sentinel-2 Dynamic World, MODIS MOD11A2, via [bengaluru-uhi-prediction](https://github.com/Rupali-Gauravaram/bengaluru-uhi-prediction) | 2022–24 | MIT |
| Daily weather 1991–2026 | ERA5 reanalysis (Copernicus C3S), same data pack | 1991–2026 | Copernicus licence |
| Monthly temperature 1901–2002 | [Open Bangalore](https://github.com/openbangalore/bangalore) | 1901–2002 | ODbL |
| Forecast | [Open-Meteo](https://open-meteo.com/) | live | CC BY 4.0 |
| Alert rules and actions | Karnataka State Heat Action Plan 2026 (KSNDMC) | 2026 | — |

Population density uses polygon areas computed from the ward boundaries. Rebuild with
`python scripts/zonal_stats_from_rasters.py` then `python scripts/build_ward_data.py`; provenance is in `data/raw/SOURCES.md`.

### Limitations
- Census data is from 2011 (the 2021 census has not been published); density and housing have changed since.
- Surface temperature is not air temperature; Landsat captures ~10:40 AM, not the afternoon peak.
- No measured ward-level data exists for drinking-water access or elderly population, so these are not used.
- The forecast model's grid over Bengaluru is coarse (several km), so many wards share hazard values —
  ward differences come mainly from vulnerability.
- ERA5 is a ~25 km reanalysis; it is 1–2 °C cooler than station extremes, but consistent over time, which is
  what trends and percentile thresholds need.
- The ML model explains about 40 % of ward-to-ward variation; it shows association, not proven cause.
- Decision support only: official alerts come from IMD / KSNDMC.
"""
)
ui.footer()
