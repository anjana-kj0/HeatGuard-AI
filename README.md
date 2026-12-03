# HeatGuard AI — Urban Heatwave Early-Warning & Response System

> Ward-level heat-risk decision support for Bengaluru: **forecast heat hazard × ward vulnerability → who needs help first, and what to do.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![Open-Meteo](https://img.shields.io/badge/Weather-Open--Meteo%20API-orange)](https://open-meteo.com/)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

**[Live demo → heatguard-bengaluru.streamlit.app](https://heatguard-bengaluru.streamlit.app/)**

![HeatGuard AI — City Overview during a simulated heatwave](screenshot/home.png)

---

## Problem statement

Rising temperatures and frequent heatwaves pose risks to human health and the environment. Existing
monitoring systems may not provide detailed **ward-level** heat-risk assessments. HeatGuard AI analyses
weather and environmental data, identifies vulnerable areas, and provides heat-risk information through
interactive dashboards for better awareness and decision-making.

## Core idea

```
Heat risk  =  Hazard (how hot will it be?)  ×  Vulnerability (who gets hurt most?)
```

| Part | Data | Method |
|---|---|---|
| **Hazard** | Hourly forecast for every ward (Open-Meteo) + 35-year ERA5 normals | **Karnataka State Heat Action Plan 2026** rules: Heat Index, above-normal temperature, warm nights |
| **Vulnerability** | 6 measured indicators for all **198 BBMP wards** | TOPSIS multi-criteria ranking, robustness-tested |
| **Risk** | Hazard level + vulnerability class | 4 × 4 risk matrix |
| **What-if** | Tree canopy → summer surface temperature | **Machine-learning model**, spatially cross-validated |
| **Response** | Risk level + each ward's weak points | Department actions from the Karnataka Heat Action Plan |

## Features

| Page | What it does |
|---|---|
| **City Overview** | Operational level, wards by risk, 7-day outlook, top-10 wards, auto-generated situation summary |
| **Heat Forecast** | 7-day alert levels for all 198 wards, with which indicator triggered each alert |
| **Risk Map** | Ward polygons coloured by risk / vulnerability / heat; **policy simulator** (tree planting via the ML model, cool roofs) |
| **Vulnerability Ranking** | TOPSIS ranking, filters, CSV export, adjustable criteria weights |
| **Action Plan** | Ward-specific actions by department and time window, referenced to the Karnataka plan; CSV export |
| **Explain a Ward** | Risk-matrix breakdown, factor contributions, ML-backed what-if |
| **Heat Model (ML)** | Model comparison with spatial cross-validation, predicted vs observed, feature importance, unexplained hotspots |
| **Robustness Check** | Entropy weights, leave-one-indicator-out, 2,000 random weightings |
| **Climate History** | 1991–2026 ERA5 trends with significance tests, alert days per year, 1901–2002 context |
| **Method & Data** | Methodology, data sources and limitations |

A sidebar **hazard scenario** switch lets you use the live forecast (any day, or the 7-day peak) or a
**simulated heatwave** to rehearse the response outside the heat season.

## Methodology

### Hazard — Karnataka State Heat Action Plan 2026 (KSNDMC)
The worst of three indicators sets each ward's level for each day (Plan Sec 2.4, 5.3):

| Indicator | Yellow | Orange | Red | Plan ref. |
|---|---|---|---|---|
| Heat Index (NWS/IMD equation, highest hourly value) | > 35 °C | > 45 °C | > 55 °C | Sec 2.3.3 |
| Max temperature above the 1991–2020 normal for the date | +1.5 °C | +3 °C | > +5 °C | Annex Table 1 |
| Warm night: min temperature vs 1991–2020 percentiles | > P90 | > P95 | > P98 | Sec 2.3.5 |

Orange needs High on two consecutive days; one Extreme day means Red (Sec 4.6). The plan is operational in the heat
season, 1 March – 30 June (Sec 1.7, 3.5); outside it only the Heat Index raises alerts. Normals and percentiles come
from ERA5 (±7-day window), shifted month by month to the IMD Bengaluru 1991–2020 station normals because ERA5 runs
~1 °C cool — uncorrected, ordinary December days showed as Orange/Red. Heat Index uses the US NWS algorithm,
verified against the NWS chart in tests.

### Vulnerability — TOPSIS on measured data
| Indicator | Source | Weight | Effect |
|---|---|---|---|
| Summer daytime surface temperature | Landsat 8/9, Mar–May 2022–26, 30 m | 20 % | hotter → more vulnerable |
| Night-time surface temperature | NASA MODIS night LST | 10 % | warmer nights → more vulnerable |
| Population density | Census 2011 ÷ ward area | 25 % | denser → more vulnerable |
| Heat-trapping roofs | Census 2011 Houselisting (metal/asbestos, plastic, thatch) | 20 % | more → more vulnerable |
| Tree canopy | Meta / WRI canopy height (~1 m) | 15 % | more trees → less vulnerable |
| SC/ST population share | Census 2011 | 10 % | socio-economic marginalisation proxy |

Min–max normalisation (vector normalisation was dropped: it made temperature criteria inert, which the robustness
check exposed). Classes: Very High ≥ 0.54, High ≥ 0.49, Moderate ≥ 0.43 (≈ top 10 % / 10 % / 20 %).

**Robustness:** data-driven entropy weights agree with the expert weights (rank correlation 0.84, 16 of the top 20
wards shared). Removing the SC/ST indicator keeps 19 of the top 20 unchanged. Across 2,000 random weightings, a core
set of wards stays in the top 20 in ≥ 90 % of runs.

### Machine learning — summer surface-temperature model
* Predicts Landsat summer surface temperature from tree canopy, green and built-up cover, density and location.
* **Spatial cross-validation** (8 geographic clusters held out in turn); five models compared.
* Best model: linear regression on land cover + density — MAE 0.59 °C, R² 0.42, 27 % better than predicting the
  mean — and safe for what-ifs (more trees can never mean hotter). **+10 pp tree canopy ≈ −0.7 °C.**
* Residuals flag **unexplained hotspots** — Peenya Industrial Area, K R Market, HAL Airport.

### Climate history (ERA5, 1991–2026)
* Daytime highs **+0.20 °C/decade** (p = 0.003); night-time lows **+0.39 °C/decade** (p < 0.001).
* Heat-season days meeting the Karnataka-plan alert criteria average ~36 a year; their trend (+4 per decade) is not
  statistically significant — year-to-year swings (2014, 2016, 2019, 2024 were bad years) dominate.
* 1901–2002 monthly series: +0.66 °C per century. A 2013–2024 window alone shows no significant trend.
* Historical Heat Index uses a **constant-dew-point** estimate of humidity at the hottest hour; on real hourly
  forecast data it cuts the error of the naive method by about 70 %.

### Risk matrix
| Hazard ↓ / Vulnerability → | Low | Moderate | High | Very High |
|---|---|---|---|---|
| **Red** | High | Severe | Severe | Severe |
| **Orange** | Watch | High | High | Severe |
| **Yellow** | Low | Watch | Watch | High |
| **Green** | Low | Low | Low | Low |

## Project structure

```
heatguardai.py              ← entry point: navigation + shared sidebar
heatguard/                  ← core logic (no page code)
├── config.py               ← ALL thresholds, weights, colours, paths
├── heat.py                 ← NWS Heat Index, dew-point humidity correction, IMD levels
├── hazard.py               ← Karnataka HAP multi-indicator alert rules, ERA5 normals
├── topsis.py               ← TOPSIS engine + factor contributions
├── robustness.py           ← entropy weights, leave-one-out, Monte Carlo
├── model.py                ← ML surface-temperature model (spatial CV)
├── risk.py                 ← vulnerability classes, risk matrix, action plans
├── weather.py              ← Open-Meteo ward forecast + offline fallback
├── data.py                 ← loading and validation
└── ui.py                   ← shared context, sidebar scenario, badges
views/                      ← one file per page
scripts/                    ← rebuild data/processed from data/raw
data/raw/                   ← original public datasets + SOURCES.md (provenance, licences)
data/processed/             ← app-ready ward data, boundaries, ERA5 daily weather
powerbi/README.md           ← how to refresh the Power BI report
tests/                      ← 80 tests incl. a real captured API response
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run heatguardai.py
```

Open http://localhost:8501. Internet is needed for the live forecast and the map basemap.

### Tests
```bash
pip install -r requirements-dev.txt
pytest
```
80 tests: Heat Index vs the NWS chart, Karnataka-plan alert rules, dew-point correction checked on real hourly
data, TOPSIS maths, Census figures vs official values, robustness, ML sanity (trees never warm a ward, effect size
plausible), the live-forecast path end-to-end on a real Open-Meteo response, and every page run headless.

### Rebuild the data
```bash
pip install -r requirements-dev.txt
python scripts/zonal_stats_from_rasters.py
python scripts/build_ward_data.py
```

## Data

All indicators are **measured public data**; provenance and licences are in [`data/raw/SOURCES.md`](data/raw/SOURCES.md).

| Dataset | Source | Licence |
|---|---|---|
| 198 ward boundaries | BBMP 2010 delimitation via DataMeet | CC BY-SA 2.5 IN |
| Population, SC/ST, roof material | Census of India 2011 (via OpenCity) | Government open data |
| Summer day / night surface temperature | Landsat 8/9 (USGS), MODIS (NASA) | Public domain |
| Tree canopy | Meta / WRI canopy height | CC BY 4.0 |
| Green / built-up cover | Sentinel-2 Dynamic World (via `bengaluru-uhi-prediction`) | MIT |
| Daily weather 1991–2026 | ERA5 (Copernicus C3S) | Copernicus licence |
| Monthly temperature 1901–2002 | Open Bangalore | ODbL |
| Live forecast | Open-Meteo | CC BY 4.0 |
| Alert rules and actions | Karnataka State Heat Action Plan 2026 (KSNDMC) | — |

## Limitations

* Census data is from 2011 (the 2021 census has not been published).
* Surface temperature is not air temperature; Landsat passes over at ~10:40 AM, not the afternoon peak.
* No measured ward-level data exists for drinking-water access or elderly population.
* The forecast model's grid over Bengaluru is several km wide, so many wards share hazard values.
* ERA5 (~25 km) runs 1–2 °C below station extremes but is consistent over time.
* The ML model explains ~40 % of ward differences and shows association, not proven cause.
* Decision support only: official alerts come from IMD / KSNDMC.

## Roadmap

- [x] Ward-level forecast with Karnataka Heat Action Plan alert rules
- [x] Measured indicators for all 198 BBMP wards (Census 2011, Landsat, MODIS, canopy)
- [x] TOPSIS vulnerability with robustness checks
- [x] ML surface-temperature model powering what-ifs
- [x] 35-year ERA5 climate history with significance-tested trends
- [x] Automated tests
- [ ] Migrate to the 2025 Greater Bengaluru (369-ward) boundaries
- [ ] SMS / WhatsApp alerts (Twilio)
- [ ] Kannada and Hindi interface

## Academic context

Developed as a final-year Data Science project at **Ramaiah University of Applied Sciences**, Bengaluru.
Originally aligned with **Microsoft Imagine Cup 2026** (Social Impact track).

## License

MIT — see [LICENSE](LICENSE). Weather data © [Open-Meteo](https://open-meteo.com/) (CC BY 4.0).

> *"Every degree matters. Every ward counts."*
