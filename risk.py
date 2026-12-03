"""
Ward vulnerability scoring, today's heat risk, and action plans.

    Heat risk = Hazard (how hot it will feel)  ×  Vulnerability (who gets hurt)

* Hazard comes from the forecast Heat Index (IMD colour code).
* Vulnerability comes from TOPSIS over ward indicators.
* The two are combined with the risk matrix in config.RISK_MATRIX.
"""
import numpy as np
import pandas as pd

from . import config
from .topsis import TopsisReference, run_topsis

CRITERIA_COLS = [c.column for c in config.CRITERIA]


def _weights_vector(weights: dict | None) -> list[float]:
    weights = weights or config.DEFAULT_WEIGHTS
    return [float(weights.get(c.column, 0.0)) for c in config.CRITERIA]


def _directions() -> list[int]:
    return [c.direction for c in config.CRITERIA]


def vulnerability_class(score: float) -> str:
    t = config.VULN_THRESHOLDS
    if score >= t["Very High"]:
        return "Very High"
    if score >= t["High"]:
        return "High"
    if score >= t["Moderate"]:
        return "Moderate"
    return "Low"


def score_vulnerability(wards: pd.DataFrame, weights: dict | None = None):
    """Add VULN_SCORE, VULN_RANK and VULN_CLASS columns. Returns (df, TopsisResult)."""
    result = run_topsis(wards[CRITERIA_COLS].values, _weights_vector(weights), _directions())
    out = wards.copy()
    out["VULN_SCORE"] = result.scores
    out["VULN_RANK"] = out["VULN_SCORE"].rank(ascending=False, method="min").astype(int)
    out["VULN_CLASS"] = out["VULN_SCORE"].apply(vulnerability_class)
    return out, result


def rescore(wards_modified: pd.DataFrame, reference: TopsisReference, weights: dict | None = None) -> np.ndarray:
    """Score modified indicator values against the BASELINE reference (for simulations)."""
    return run_topsis(
        wards_modified[CRITERIA_COLS].values, _weights_vector(weights), _directions(), reference
    ).scores


def combined_risk(hazard: str, vuln_class: str) -> str:
    row = config.HAZARD_LEVELS.index(hazard)
    col = config.VULN_CLASSES.index(vuln_class)
    return config.RISK_MATRIX[row][col]


def add_today_risk(wards: pd.DataFrame, hazard_by_ward: pd.DataFrame) -> pd.DataFrame:
    """
    hazard_by_ward: columns Ward, HI_max, Hazard (for the selected day).
    Adds HI_max, HAZARD, RISK and a sort key RISK_ORDER.
    """
    out = wards.merge(hazard_by_ward[["Ward", "HI_max", "Hazard"]], on="Ward", how="left")
    out["Hazard"] = out["Hazard"].fillna("GREEN")
    out = out.rename(columns={"Hazard": "HAZARD"})
    out["RISK"] = [combined_risk(h, v) for h, v in zip(out["HAZARD"], out["VULN_CLASS"])]
    out["RISK_ORDER"] = out["RISK"].map({lvl: i for i, lvl in enumerate(config.HAZARD_LEVELS)})
    return out.sort_values(["RISK_ORDER", "VULN_SCORE"], ascending=[False, False]).reset_index(drop=True)


# ── Action plans ──────────────────────────────────────────────────────
# Adapted from the Karnataka State Heat Action Plan 2026 (KSNDMC): Quick Action Matrix
# (Sec 5.5, Table 3), department SOPs in the Annexures, and Sections 3.2–3.6, 4.6, 4.10, 6.
# Each action: (when, department, action, plan reference)
WHEN = ["Within 2–3 h", "Same day", "Daily while alert lasts", "Before / early heat season"]
TIME_ORDER = WHEN

DM, HEALTH, WATER, LABOUR = "Disaster Management (GBADMA)", "Health", "Water Supply (BWSSB)", "Labour"
EDU, POWER, CITY, FIRE, COMMS = "Education", "Power (BESCOM)", "City Corporation (GBA)", "Fire & Emergency", "Public communication"

BASE_ACTIONS = {
    "RED": [
        ("Within 2–3 h", DM, "Red alert declared by KSDMA Commissioner with KSNDMC; activate control room", "Sec 3.6, 4.6"),
        ("Within 2–3 h", COMMS, "Urgent advisories via media, FM radio, PA systems, WhatsApp, Anganwadi: stay indoors 11 AM–4 PM, call 108", "Annex 8"),
        ("Same day", HEALTH, "Activate heat-illness treatment areas at all levels; Cool First protocol; backup power for critical areas", "Annex 9"),
        ("Same day", WATER, "Ensure uninterrupted drinking water; tankers to all water-stressed locations", "Annex 4"),
        ("Same day", LABOUR, "Enforce work-timing restrictions; reschedule non-essential outdoor work; advisories to gig workers via platforms", "Annex 1"),
        ("Same day", EDU, "Avoid classes and exams at peak heat; review schedule changes or temporary closure", "Annex 7"),
        ("Same day", POWER, "Uninterrupted power to hospitals, PHCs, water systems and cooling centres", "Annex 6"),
        ("Same day", FIRE, "High alert and rapid response; coordinate with police and BESCOM", "Fire SOP"),
        ("Daily while alert lasts", HEALTH, "Heatstroke calls are priority 108 calls; report heat deaths to CMO and SDMA", "Sec 6.3.2, Annex 9"),
        ("Daily while alert lasts", WATER, "Twice-daily monitoring of critical water systems", "Annex 4"),
    ],
    "ORANGE": [
        ("Within 2–3 h", DM, "Orange alert declared by Deputy Commissioner; inform Health Department within 2 h", "Sec 3.6, 4.10"),
        ("Same day", CITY, "Open cooling centres in public buildings (not tin / asbestos-roofed); extend park hours; portable drinking water", "Sec 3.2.3, Annex 14"),
        ("Same day", HEALTH, "Designate heat-illness beds; full ORS / IV stocks; coordinate with 108; start cooling immediately", "Annex 9"),
        ("Same day", WATER, "Prioritise drinking water; deploy tankers to water-stressed areas; power priority for pumping", "Annex 4"),
        ("Same day", LABOUR, "Shift outdoor work to early morning / evening; mandatory shaded breaks; ORS at worksites", "Annex 1"),
        ("Same day", EDU, "Move school activities to cooler hours; avoid intensive labs at peak heat", "Annex 7"),
        ("Same day", POWER, "Prioritise supply to hospitals, PHCs, water systems and cooling centres", "Annex 6"),
        ("Daily while alert lasts", COMMS, "Daily public health advisory showing the alert colour and 108", "Annex 8"),
        ("Daily while alert lasts", HEALTH, "Report suspected heat deaths within 24 h", "Annex 9"),
    ],
    "YELLOW": [
        ("Within 2–3 h", DM, "Yellow alert declared; update the heat dashboard daily", "Sec 4.6, 4.10"),
        ("Same day", COMMS, "District advisory through PHCs, ASHA / Anganwadi workers and FM radio", "Annex 8"),
        ("Same day", HEALTH, "Check and replenish ORS, IV fluids and ice packs; sensitise staff on Cool First", "Annex 9"),
        ("Same day", WATER, "Verify water points and pumps; keep tankers on standby in high-risk wards", "Annex 4"),
        ("Same day", LABOUR, "Hydration awareness and IEC at worksites; spot inspections", "Annex 1"),
        ("Same day", EDU, "No outdoor activities 11 AM–4:30 PM; shaded waiting areas", "Annex 7"),
        ("Daily while alert lasts", POWER, "Monitor supply to hospitals, PHCs and water systems; fix faults fast", "Annex 6"),
    ],
    "GREEN": [
        ("Before / early heat season", DM, "Identify cooling-centre buildings and map tanker routes", "Annex 4, 14"),
        ("Before / early heat season", HEALTH, "Stock ORS, IV fluids, thermometers; confirm referral pathways", "Annex 9"),
        ("Before / early heat season", COMMS, "Kannada IEC with pictograms; train ASHA workers before 28 Feb", "Annex 8"),
    ],
}

# Ward-specific extras triggered by a ward's weak points (only when risk ≥ YELLOW).
DRIVER_ACTIONS = {
    "LST_Day_C": ("Same day", CITY, "Shade structures and misting at markets, bus stops and worksites in this ward", "Sec 6.1"),
    "LST_Night_C": ("Daily while alert lasts", HEALTH, "Warm nights: evening checks on elderly and sick; keep cooling centres open into the evening", "Sec 2.3.5"),
    "Pop_Density": ("Same day", DM, "Prioritise this ward for cooling-centre capacity and ASHA outreach", "Sec 3.2.6"),
    "Heat_Roof_Pct": ("Same day", HEALTH, "Door-to-door checks in homes with tin / asbestos roofs; extra precautions in such classrooms", "Annex 7, 14"),
    "Canopy_Pct": ("Same day", CITY, "Temporary shade in public spaces; list streets for tree planting after the season", "Sec 3.2.3"),
    "SCST_Pct": ("Same day", CITY, "Reach informal settlements and daily-wage / gig workers with water, ORS and alerts", "Annex 1, 8"),
}


def weak_points(row: pd.Series, city: pd.DataFrame, top_n: int = 2) -> list[str]:
    """Criteria where this ward is worst compared to the city (percentile-based)."""
    pct = {}
    for c in config.CRITERIA:
        p = (city[c.column] <= row[c.column]).mean()  # percentile of this ward
        pct[c.column] = p if c.direction > 0 else 1 - p
    ranked = sorted(pct.items(), key=lambda kv: kv[1], reverse=True)
    return [col for col, p in ranked[:top_n] if p >= 0.6]


def ward_actions(row: pd.Series, city: pd.DataFrame) -> list[tuple[str, str, str, str]]:
    level = row["RISK"]
    actions = list(BASE_ACTIONS[level])
    if level != "GREEN":
        for col in weak_points(row, city):
            if DRIVER_ACTIONS[col] not in actions:
                actions.append(DRIVER_ACTIONS[col])
    return sorted(actions, key=lambda a: TIME_ORDER.index(a[0]))
