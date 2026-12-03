"""
Heat Index (apparent temperature) and IMD hazard categories.

The Heat Index follows the US National Weather Service algorithm
(https://www.wpc.ncep.noaa.gov/html/heatindex_equation.shtml), which is the
same equation IMD uses for its experimental Heat Index:

1. Start with Steadman's simple formula.
2. If that result is >= 80 °F, use the Rothfusz regression instead,
   with the NWS low-humidity and high-humidity adjustments.

Inputs and outputs are in °C; the maths is done in °F as in the original.
"""
import math

from . import config


def c_to_f(c: float) -> float:
    return c * 9 / 5 + 32


def f_to_c(f: float) -> float:
    return (f - 32) * 5 / 9


def heat_index_c(temp_c: float, rh: float) -> float:
    """Heat Index in °C from air temperature (°C) and relative humidity (%)."""
    if temp_c is None or rh is None or math.isnan(temp_c) or math.isnan(rh):
        return float("nan")

    rh = min(max(rh, 0.0), 100.0)
    t = c_to_f(temp_c)

    # Step 1: Steadman's simple formula
    hi = 0.5 * (t + 61.0 + (t - 68.0) * 1.2 + rh * 0.094)
    if (hi + t) / 2 < 80:
        return f_to_c(hi)

    # Step 2: Rothfusz regression
    hi = (
        -42.379
        + 2.04901523 * t
        + 10.14333127 * rh
        - 0.22475541 * t * rh
        - 0.00683783 * t * t
        - 0.05481717 * rh * rh
        + 0.00122874 * t * t * rh
        + 0.00085282 * t * rh * rh
        - 0.00000199 * t * t * rh * rh
    )

    # Adjustments
    if rh < 13 and 80 <= t <= 112:
        hi -= ((13 - rh) / 4) * math.sqrt((17 - abs(t - 95)) / 17)
    elif rh > 85 and 80 <= t <= 87:
        hi += ((rh - 85) / 10) * ((87 - t) / 5)

    return f_to_c(hi)


# ── Humidity at the hottest hour (for daily data) ────────────────────
# Magnus formula constants (Alduchov & Eskridge 1996), valid −40…50 °C.
_A, _B = 17.625, 243.04


def saturation_vp(t_c: float) -> float:
    """Saturation vapour pressure (hPa)."""
    return 6.1094 * math.exp(_A * t_c / (_B + t_c))


def dewpoint_c(t_c: float, rh: float) -> float:
    g = math.log(max(rh, 0.1) / 100) + _A * t_c / (_B + t_c)
    return _B * g / (_A - g)


def rh_at_tmax(t_max: float, t_min: float, rh_mean: float) -> float:
    """
    Estimate relative humidity at the time of the daily maximum temperature.

    Daily data only gives the day's MEAN humidity, but humidity is lowest in the
    afternoon. The moisture content of the air (dew point) changes much less over
    a day than relative humidity, so we assume a constant dew point:
      1. dew point from the daily mean temperature and mean RH
      2. RH at T_max = e_s(dew point) / e_s(T_max)
    """
    t_mean = (t_max + t_min) / 2
    td = min(dewpoint_c(t_mean, rh_mean), t_max)
    return 100 * saturation_vp(td) / saturation_vp(t_max)


def daily_heat_index_c(t_max: float, t_min: float, rh_mean: float) -> float:
    """Peak-of-day Heat Index from daily max/min temperature and daily mean RH."""
    return heat_index_c(t_max, rh_at_tmax(t_max, t_min, rh_mean))


def hazard_level(hi_c: float) -> str:
    """IMD experimental Heat Index colour code for a heat index in °C."""
    if hi_c is None or math.isnan(hi_c):
        return "GREEN"
    if hi_c > config.HAZARD_THRESHOLDS["RED"]:
        return "RED"
    if hi_c > config.HAZARD_THRESHOLDS["ORANGE"]:
        return "ORANGE"
    if hi_c > config.HAZARD_THRESHOLDS["YELLOW"]:
        return "YELLOW"
    return "GREEN"
