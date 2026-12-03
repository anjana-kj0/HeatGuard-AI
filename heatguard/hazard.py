"""
Heat hazard level per ward and day, following the Karnataka State Heat Action Plan 2026 (KSNDMC).

The plan uses several indicators and takes the HIGHEST severity (Sections 2.4, 5.3):

  Indicator                     Yellow        Orange        Red           Plan reference
  Heat Index (°C)               > 35          > 45          > 55          Sec 2.3.3 (same as IMD)
  T max above normal (°C)       ≥ +1.5        ≥ +3          > +5          Annexure Table 1
  Warm night (T min percentile) > P90         > P95         > P98         Sec 2.3.5

Persistence (Sec 4.6): "High (persisting two consecutive days) triggers Orange. Extreme on any
day triggers Red." A single High day is therefore issued as Yellow.

Normals and percentiles come from ERA5 daily data for the WMO standard period 1991–2020,
using a ±7-day window around each calendar day, shifted month by month so their averages match
the IMD Bengaluru station normals (ERA5 runs ~1 °C cool; uncorrected, ordinary days look "above normal").

Season (Sec 1.7, 3.5): the plan is operational 1 March – 30 June. Outside that season the
temperature-anomaly and warm-night indicators are still computed and shown, but only the Heat
Index can raise an alert.
"""
import numpy as np
import pandas as pd

from . import config

LEVELS = config.HAZARD_LEVELS  # GREEN, YELLOW, ORANGE, RED
RANK = {lvl: i for i, lvl in enumerate(LEVELS)}
BASE_YEARS = (1991, 2020)
WINDOW = 7

ANOMALY_THRESHOLDS = {"YELLOW": 1.5, "ORANGE": 3.0, "RED": 5.0}
INDICATOR_NAMES = {"Lvl_HI": "Heat Index", "Lvl_Anom": "Above-normal temperature", "Lvl_Night": "Warm night"}


def _monthly_offset(d: pd.DataFrame, col: str, target: list[float]) -> np.ndarray:
    """Daily offset (366 values) that shifts ERA5's monthly means onto the station normals,
    linearly interpolated between mid-month points so there are no jumps at month boundaries."""
    era5 = d.groupby(d["DATE"].dt.month)[col].mean().reindex(range(1, 13)).to_numpy()
    delta = np.array(target) - era5
    mid = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
    x = np.concatenate([mid - 366, mid, mid + 366])
    y = np.concatenate([delta, delta, delta])
    return np.interp(np.arange(1, 367), x, y)


def compute_normals(daily: pd.DataFrame, bias_correct: bool = True) -> pd.DataFrame:
    """daily: DATE, T2M_MAX, T2M_MIN. Returns one row per day-of-year (1–366)."""
    d = daily[(daily["DATE"].dt.year >= BASE_YEARS[0]) & (daily["DATE"].dt.year <= BASE_YEARS[1])]
    doy = d["DATE"].dt.dayofyear.to_numpy()
    rows = []
    for day in range(1, 367):
        diff = np.abs(doy - day)
        win = d[np.minimum(diff, 366 - diff) <= WINDOW]
        rows.append({
            "doy": day,
            "tmax_normal": win["T2M_MAX"].mean(),
            "tmin_p90": win["T2M_MIN"].quantile(0.90),
            "tmin_p95": win["T2M_MIN"].quantile(0.95),
            "tmin_p98": win["T2M_MIN"].quantile(0.98),
        })
    out = pd.DataFrame(rows).set_index("doy")
    if bias_correct:
        dmax = _monthly_offset(d, "T2M_MAX", config.IMD_NORMAL_TMAX)
        dmin = _monthly_offset(d, "T2M_MIN", config.IMD_NORMAL_TMIN)
        out["tmax_normal"] += dmax
        for p in ("tmin_p90", "tmin_p95", "tmin_p98"):
            out[p] += dmin
    return out


def level_from_anomaly(anom: float) -> str:
    if pd.isna(anom):
        return "GREEN"
    if anom > ANOMALY_THRESHOLDS["RED"]:
        return "RED"
    if anom >= ANOMALY_THRESHOLDS["ORANGE"]:
        return "ORANGE"
    if anom >= ANOMALY_THRESHOLDS["YELLOW"]:
        return "YELLOW"
    return "GREEN"


def level_from_night(tmin: float, p90: float, p95: float, p98: float) -> str:
    if pd.isna(tmin):
        return "GREEN"
    if tmin > p98:
        return "RED"
    if tmin > p95:
        return "ORANGE"
    if tmin > p90:
        return "YELLOW"
    return "GREEN"


def apply_persistence(levels: list[str]) -> list[str]:
    """Plan Sec 4.6: Orange needs High on two consecutive days; Red on any Extreme day."""
    out = []
    for i, lvl in enumerate(levels):
        if lvl == "ORANGE":
            prev_high = i > 0 and RANK[levels[i - 1]] >= RANK["ORANGE"]
            next_high = i + 1 < len(levels) and RANK[levels[i + 1]] >= RANK["ORANGE"]
            out.append("ORANGE" if prev_high or next_high else "YELLOW")
        else:
            out.append(lvl)
    return out


def classify(daily: pd.DataFrame, normals: pd.DataFrame) -> pd.DataFrame:
    """
    daily: Ward, Date, T_max, T_min, HI_max (+ existing Hazard from Heat Index alone).
    Adds Normal_Tmax, Tmax_Anom, Lvl_HI, Lvl_Anom, Lvl_Night, Hazard (final), Hazard_Driver.
    """
    from .heat import hazard_level

    d = daily.copy()
    doy = pd.to_datetime(d["Date"]).dt.dayofyear
    n = normals.loc[doy].reset_index(drop=True)
    d = d.reset_index(drop=True)
    d["Normal_Tmax"] = n["tmax_normal"].round(1)
    d["Tmax_Anom"] = (d["T_max"] - n["tmax_normal"]).round(1)
    d["Lvl_HI"] = d["HI_max"].apply(hazard_level)
    d["Lvl_Anom"] = d["Tmax_Anom"].apply(level_from_anomaly)
    d["Lvl_Night"] = [level_from_night(t, a, b, c) for t, a, b, c in
                      zip(d["T_min"], n["tmin_p90"], n["tmin_p95"], n["tmin_p98"])]

    d["In_Season"] = pd.to_datetime(d["Date"]).dt.month.isin(config.HEAT_SEASON_MONTHS)
    cols = list(INDICATOR_NAMES)
    active = d[cols].copy()
    active.loc[~d["In_Season"], ["Lvl_Anom", "Lvl_Night"]] = "GREEN"   # plan operational Mar–Jun only
    raw = active.apply(lambda r: max(r, key=RANK.get), axis=1)
    d["Raw_Level"] = raw
    d["Hazard_Driver"] = [
        ", ".join(INDICATOR_NAMES[c] for c in cols if a[c] == lvl and a[c] != "GREEN") or "—"
        for (_, a), lvl in zip(active.iterrows(), raw)]
    d = d.sort_values(["Ward", "Date"])
    d["Hazard"] = d.groupby("Ward")["Raw_Level"].transform(lambda s: pd.Series(apply_persistence(list(s)), index=s.index))
    return d.reset_index(drop=True)


def in_heat_season(date) -> bool:
    """Karnataka heat season: 1 March – 30 June (Sec 3.5)."""
    return 3 <= date.month <= 6
