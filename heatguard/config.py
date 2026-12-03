"""
Central configuration for HeatGuard AI.

Every threshold, weight and file path lives here so that all pages use
exactly the same numbers. If you want to change how the app behaves,
change it in this file only.
"""
from dataclasses import dataclass
from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

WARDS_CSV = DATA_DIR / "wards.csv"  # built by scripts/build_ward_data.py
WARD_BOUNDARIES_GEOJSON = DATA_DIR / "heatguard_ward_boundaries.geojson"
HISTORY_CSV = DATA_DIR / "daily_weather_era5.csv"  # ERA5 daily, 1991–2026
LONG_TERM_CSV = ROOT / "data" / "raw" / "bengaluru_monthly_mean_temp_1901_2002.csv"

# ── City ─────────────────────────────────────────────────────────────
CITY_NAME = "Bengaluru"
CITY_LAT, CITY_LON = 12.9716, 77.5946
TIMEZONE = "Asia/Kolkata"
FORECAST_DAYS = 7


# ── Vulnerability criteria (TOPSIS) ──────────────────────────────────
@dataclass(frozen=True)
class Criterion:
    column: str      # column name in data/processed/wards.csv
    label: str       # human-readable name shown in the app
    weight: float    # default weight (all weights sum to 1)
    direction: int   # +1: higher value = MORE vulnerable, -1: higher value = LESS vulnerable
    unit: str


# All indicators are measured, public data (see data/raw/SOURCES.md).
CRITERIA = [
    Criterion("LST_Day_C", "Summer daytime surface temp", 0.20, +1, "°C, Landsat Mar–May"),
    Criterion("LST_Night_C", "Night-time surface temp", 0.10, +1, "°C, MODIS"),
    Criterion("Pop_Density", "Population density", 0.25, +1, "people/km²"),
    Criterion("Heat_Roof_Pct", "Heat-trapping roofs", 0.20, +1, "% of households"),
    Criterion("Canopy_Pct", "Tree canopy", 0.15, -1, "% of ward area"),
    Criterion("SCST_Pct", "SC/ST population", 0.10, +1, "% of residents"),
]
DEFAULT_WEIGHTS = {c.column: c.weight for c in CRITERIA}

# Vulnerability classes, applied to the TOPSIS closeness score (0–1).
# Fixed cut-offs set at the baseline (default-weight) score distribution:
# roughly the top 10 % of wards = Very High, next 20 % = High, next 30 % = Moderate.
# They stay fixed so simulations can move a ward into a lower class.
VULN_CLASSES = ["Low", "Moderate", "High", "Very High"]
VULN_THRESHOLDS = {"Very High": 0.54, "High": 0.49, "Moderate": 0.43}

# ── Heat hazard: IMD experimental Heat Index colour codes ────────────
# Source: Ministry of Earth Sciences / PIB release 1941012 (20 Jul 2023)
#   Green  < 35 °C | Yellow 36–45 °C | Orange 46–55 °C | Red > 55 °C
HAZARD_LEVELS = ["GREEN", "YELLOW", "ORANGE", "RED"]
HAZARD_THRESHOLDS = {"YELLOW": 35.0, "ORANGE": 45.0, "RED": 55.0}  # HI strictly above
HAZARD_MEANING = {
    "GREEN": "No heat stress expected",
    "YELLOW": "Heat discomfort — take care",
    "ORANGE": "High heat stress — be prepared",
    "RED": "Extreme heat stress — take action",
}

# ── Official station normals used to bias-correct ERA5 ───────────────
# India Meteorological Department, Bengaluru, 1991–2020 mean daily max / min (°C), Jan–Dec,
# as tabulated in "Climate data for Bengaluru (1991–2020)" (Wikipedia, source: IMD).
# ERA5 (~25 km grid) runs ~1 °C cooler than the city station, which would inflate every
# "above normal" comparison against a forecast; we shift ERA5's normals by the monthly difference.
IMD_NORMAL_TMAX = [28.4, 30.9, 33.4, 34.1, 33.1, 29.7, 28.3, 28.1, 28.6, 28.5, 27.4, 26.9]
IMD_NORMAL_TMIN = [16.1, 17.6, 20.2, 22.1, 21.8, 20.6, 20.1, 20.0, 20.0, 19.8, 18.3, 16.4]

# Karnataka heat season (HAP 2026 Sec 3.5); the plan is "operational during the heat season" (Sec 1.7).
# Outside it, only the Heat Index indicator raises alerts.
HEAT_SEASON_MONTHS = (3, 4, 5, 6)

# ── Today's ward heat risk = hazard × vulnerability (risk matrix) ────
# Rows: hazard level (GREEN..RED). Columns: vulnerability (Low..Very High).
RISK_MATRIX = [
    ["GREEN",  "GREEN",  "GREEN",  "GREEN"],
    ["GREEN",  "YELLOW", "YELLOW", "ORANGE"],
    ["YELLOW", "ORANGE", "ORANGE", "RED"],
    ["ORANGE", "RED",    "RED",    "RED"],
]
RISK_LABELS = {"GREEN": "Low", "YELLOW": "Watch", "ORANGE": "High", "RED": "Severe"}

# ── Colours (shared by every chart and badge) ────────────────────────
LEVEL_COLORS = {
    "GREEN": "#2e9e5b",
    "YELLOW": "#e3b505",
    "ORANGE": "#e67e22",
    "RED": "#d63031",
}
VULN_COLORS = {
    "Low": "#7fb8a4",
    "Moderate": "#f0c75e",
    "High": "#e8833a",
    "Very High": "#b8302a",
}
