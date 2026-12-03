"""
Ward-level 7-day forecast from Open-Meteo (free, no API key, CC BY 4.0).

One request fetches HOURLY temperature and humidity for every ward centroid.
For each ward and day we take the peak hourly Heat Index — this pairs each
hour's temperature with that same hour's humidity, which is more accurate
than combining the day's maximum temperature with the day's mean humidity.

If the API can't be reached, we fall back to the climatological average for
these calendar dates from the ERA5 1991–2026 history, and say so clearly.
"""
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import requests
import streamlit as st

from . import config
from .heat import hazard_level, heat_index_c, rh_at_tmax

API_URL = "https://api.open-meteo.com/v1/forecast"
HOURLY_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m"]


def parse_open_meteo(payload, wards: list[str]) -> pd.DataFrame:
    """Turn an Open-Meteo response (one object, or a list for many locations) into hourly rows."""
    locations = payload if isinstance(payload, list) else [payload]
    if len(locations) != len(wards):
        raise ValueError(f"Expected {len(wards)} locations, got {len(locations)}")

    frames = []
    for ward, loc in zip(wards, locations):
        hourly = loc["hourly"]
        frames.append(pd.DataFrame({
            "Ward": ward,
            "time": pd.to_datetime(hourly["time"]),
            "temp": hourly["temperature_2m"],
            "rh": hourly["relative_humidity_2m"],
            "precip": hourly.get("precipitation", [np.nan] * len(hourly["time"])),
            "wind": hourly.get("wind_speed_10m", [np.nan] * len(hourly["time"])),
        }))
    df = pd.concat(frames, ignore_index=True)
    df[["temp", "rh", "precip", "wind"]] = df[["temp", "rh", "precip", "wind"]].astype(float)
    df["HI"] = [heat_index_c(t, r) for t, r in zip(df["temp"], df["rh"])]
    return df


def daily_from_hourly(hourly: pd.DataFrame) -> pd.DataFrame:
    hourly = hourly.dropna(subset=["temp", "rh"]).copy()
    hourly["Date"] = hourly["time"].dt.date
    idx_peak = hourly.groupby(["Ward", "Date"])["HI"].idxmax()
    peak = hourly.loc[idx_peak, ["Ward", "Date", "HI", "rh", "time"]].rename(
        columns={"HI": "HI_max", "rh": "RH_at_peak", "time": "Peak_time"}
    )
    agg = hourly.groupby(["Ward", "Date"]).agg(
        T_max=("temp", "max"),
        T_min=("temp", "min"),
        RH_mean=("rh", "mean"),
        Precip_mm=("precip", "sum"),
        Wind_max=("wind", "max"),
    ).reset_index()
    daily = agg.merge(peak, on=["Ward", "Date"])
    daily["Hazard"] = daily["HI_max"].apply(hazard_level)
    return daily.round(1)


def climatology_fallback(history: pd.DataFrame, wards: list[str], start: date,
                         days: int = config.FORECAST_DAYS) -> pd.DataFrame:
    """Average conditions for the same calendar days (±3 days) across the history years."""
    doy = history["DATE"].dt.dayofyear
    rows = []
    for i in range(days):
        d = start + timedelta(days=i)
        target = d.timetuple().tm_yday
        diff = np.minimum(abs(doy - target), 366 - abs(doy - target))
        window = history[diff <= 3]
        t_max, t_min, rh = window["T2M_MAX"].mean(), window["T2M_MIN"].mean(), window["RH2M"].mean()
        rh_peak = rh_at_tmax(t_max, t_min, rh)
        hi = heat_index_c(t_max, rh_peak)
        for w in wards:
            rows.append({
                "Ward": w, "Date": d, "T_max": t_max, "T_min": t_min, "RH_mean": rh,
                "Precip_mm": np.nan, "Wind_max": np.nan, "HI_max": hi,
                "RH_at_peak": rh_peak, "Peak_time": pd.NaT, "Hazard": hazard_level(hi),
            })
    return pd.DataFrame(rows).round(1)


@st.cache_data(ttl=3 * 3600, show_spinner="Fetching ward-level forecast from Open-Meteo…")
def fetch_ward_forecast(wards: tuple, lats: tuple, lons: tuple):
    """Returns (hourly_df, fetched_at). Raises on any network/format problem."""
    params = {
        "latitude": ",".join(f"{x:.4f}" for x in lats),
        "longitude": ",".join(f"{x:.4f}" for x in lons),
        "hourly": ",".join(HOURLY_VARS),
        "forecast_days": config.FORECAST_DAYS,
        "timezone": config.TIMEZONE,
    }
    resp = requests.get(API_URL, params=params, timeout=15)
    resp.raise_for_status()
    hourly = parse_open_meteo(resp.json(), list(wards))
    return hourly, datetime.now().astimezone()


def _classify(daily: pd.DataFrame, normals: pd.DataFrame | None) -> pd.DataFrame:
    """Apply the Karnataka Heat Action Plan multi-indicator rules (heatguard.hazard)."""
    if normals is None:
        return daily
    from .hazard import classify
    return classify(daily, normals)


GRID_STEP = 0.05  # degrees (~5 km): forecast-model cells are this size or larger


def forecast_points(wards: pd.DataFrame) -> pd.DataFrame:
    """Snap ward centroids to a ~5 km grid so neighbouring wards share one API location."""
    pts = wards[["Ward", "lat", "lon"]].copy()
    pts["glat"] = (pts["lat"] / GRID_STEP).round() * GRID_STEP
    pts["glon"] = (pts["lon"] / GRID_STEP).round() * GRID_STEP
    pts["point"] = pts["glat"].round(3).astype(str) + "," + pts["glon"].round(3).astype(str)
    return pts


def get_forecast(wards: pd.DataFrame, history: pd.DataFrame, today: date, normals: pd.DataFrame | None = None):
    """
    Returns dict with:
      daily   – one row per ward per day
      hourly  – hourly rows per forecast point (None in fallback mode)
      live    – True if data came from the API
      source  – human-readable description of where the numbers come from
    """
    pts = forecast_points(wards)
    uniq = pts.drop_duplicates("point")
    try:
        hourly, fetched_at = fetch_ward_forecast(
            tuple(uniq["point"]), tuple(uniq["glat"]), tuple(uniq["glon"])
        )
        daily_pts = daily_from_hourly(hourly).rename(columns={"Ward": "point"})
        daily = pts[["Ward", "point"]].merge(daily_pts, on="point").drop(columns="point")
        return {
            "daily": _classify(daily, normals),
            "hourly": hourly,
            "live": True,
            "points": len(uniq),
            "source": f"Open-Meteo live forecast · fetched {fetched_at:%d %b %Y, %H:%M}",
        }
    except Exception as exc:  # network blocked, API down, unexpected format…
        return {
            "daily": _classify(climatology_fallback(history, list(wards["Ward"]), today), normals),
            "hourly": None,
            "live": False,
            "points": len(uniq),
            "source": "Offline fallback · ERA5 1991–2026 average for these dates",
            "error": str(exc),
        }
