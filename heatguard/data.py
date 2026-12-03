"""
Loading and validating the project's data files.

Pure loader functions (`read_*`) don't use Streamlit, so tests can call them.
The `load_*` wrappers add Streamlit caching for the app.
"""
import json

import pandas as pd
import streamlit as st

from . import config
from .heat import daily_heat_index_c, hazard_level, heat_index_c, rh_at_tmax


class DataError(RuntimeError):
    """Raised when a required data file is missing or malformed."""


def _read_csv(path, required: set[str]) -> pd.DataFrame:
    if not path.exists():
        raise DataError(f"Missing data file: data/processed/{path.name}")
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    missing = required - set(df.columns)
    if missing:
        raise DataError(f"{path.name} is missing columns: {sorted(missing)}")
    return df


def read_wards() -> pd.DataFrame:
    """One row per ward with every indicator (built by scripts/build_ward_data.py)."""
    required = {"ward_no", "Ward", "Zone", "lat", "lon", "Population", "Built_Up", "Green_Cover",
                *[c.column for c in config.CRITERIA]}
    wards = _read_csv(config.WARDS_CSV, required)
    if wards["Ward"].duplicated().any():
        raise DataError("Duplicate ward names in wards.csv")
    if wards[list(required - {"Ward", "Zone"})].isna().any().any():
        raise DataError("wards.csv has missing values — rebuild it with scripts/build_ward_data.py")
    return wards


def read_geojson() -> dict | None:
    if not config.WARD_BOUNDARIES_GEOJSON.exists():
        return None
    with open(config.WARD_BOUNDARIES_GEOJSON, encoding="utf-8") as f:
        return json.load(f)


def read_history() -> pd.DataFrame:
    """
    Daily city weather from ERA5, 1991 onwards (T2M_MAX, T2M_MIN, RH2M).
    Heat Index is recomputed with the same NWS algorithm and IMD scale used
    by the live forecast. Humidity at the hottest hour is estimated from the
    daily mean (constant dew point) — see heat.rh_at_tmax.
    HEAT_INDEX_NAIVE keeps the old method (T max + daily-mean RH) for comparison.
    """
    h = _read_csv(config.HISTORY_CSV, {"DATE", "T2M_MAX", "T2M_MIN", "RH2M"})
    h["DATE"] = pd.to_datetime(h["DATE"])
    h = h[["DATE", "T2M_MAX", "T2M_MIN", "RH2M"]].dropna().sort_values("DATE")
    h["RH_AT_TMAX"] = [rh_at_tmax(a, b, r) for a, b, r in zip(h["T2M_MAX"], h["T2M_MIN"], h["RH2M"])]
    h["HEAT_INDEX"] = [daily_heat_index_c(a, b, r) for a, b, r in zip(h["T2M_MAX"], h["T2M_MIN"], h["RH2M"])]
    h["HEAT_INDEX_NAIVE"] = [heat_index_c(t, rh) for t, rh in zip(h["T2M_MAX"], h["RH2M"])]
    h["HAZARD"] = h["HEAT_INDEX"].apply(hazard_level)
    h["YEAR"] = h["DATE"].dt.year
    h["MONTH"] = h["DATE"].dt.month
    return h.reset_index(drop=True)


def read_long_term() -> pd.DataFrame | None:
    """Annual mean temperature 1901–2002 (monthly series, Open Bangalore / ODbL)."""
    if not config.LONG_TERM_CSV.exists():
        return None
    m = pd.read_csv(config.LONG_TERM_CSV)
    months = [c for c in m.columns if c != "Year"]
    return pd.DataFrame({"YEAR": m["Year"].astype(int), "T_MEAN": m[months].astype(float).mean(axis=1)})


@st.cache_data(show_spinner=False)
def load_normals(bias_correct: bool = True) -> pd.DataFrame:
    """bias_correct=True for comparing a FORECAST with normals (station-matched);
    False for classifying ERA5's own history against ERA5's own normals."""
    from .hazard import compute_normals
    return compute_normals(load_history(), bias_correct=bias_correct)


@st.cache_data(show_spinner=False)
def load_long_term() -> pd.DataFrame | None:
    return read_long_term()


@st.cache_data(show_spinner=False)
def load_wards() -> pd.DataFrame:
    return read_wards()


@st.cache_data(show_spinner=False)
def load_geojson() -> dict | None:
    return read_geojson()


@st.cache_data(show_spinner=False)
def load_history() -> pd.DataFrame:
    return read_history()
