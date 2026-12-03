import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from heatguard import config, hazard, model, robustness
from heatguard.data import read_geojson, read_history, read_long_term, read_wards
from heatguard.heat import c_to_f, dewpoint_c, f_to_c, hazard_level, heat_index_c, rh_at_tmax
from heatguard.risk import (add_today_risk, combined_risk, rescore, score_vulnerability,
                            vulnerability_class, ward_actions)
from heatguard.topsis import contributions, run_topsis
from heatguard.weather import climatology_fallback, daily_from_hourly, parse_open_meteo


# ── Heat index: values from the NWS heat index chart (°F) ────────────
@pytest.mark.parametrize("t_f, rh, expected_f", [
    (90, 40, 91), (100, 40, 109), (90, 70, 106), (96, 50, 108), (86, 90, 105), (80, 40, 80),
])
def test_heat_index_matches_nws_chart(t_f, rh, expected_f):
    assert c_to_f(heat_index_c(f_to_c(t_f), rh)) == pytest.approx(expected_f, abs=1.5)


def test_heat_index_low_temp_uses_simple_formula():
    # Rothfusz alone gives nonsense at low temperatures; NWS simple formula ~ air temp
    assert heat_index_c(20, 50) == pytest.approx(19.5, abs=1.0)


def test_heat_index_handles_nan():
    assert np.isnan(heat_index_c(float("nan"), 50))


@pytest.mark.parametrize("hi, level", [
    (30, "GREEN"), (35, "GREEN"), (35.1, "YELLOW"), (45, "YELLOW"),
    (45.5, "ORANGE"), (55, "ORANGE"), (56, "RED"),
])
def test_imd_hazard_levels(hi, level):
    assert hazard_level(hi) == level


# ── TOPSIS ───────────────────────────────────────────────────────────
def test_topsis_extremes():
    m = [[10, 1], [5, 5], [0, 10]]           # crit 1: +, crit 2: −
    r = run_topsis(m, [0.5, 0.5], [+1, -1])
    assert r.scores[0] == pytest.approx(1.0)  # most vulnerable on both
    assert r.scores[2] == pytest.approx(0.0)
    assert 0 < r.scores[1] < 1


def test_topsis_fixed_reference_detects_uniform_improvement():
    m = np.array([[10, 1], [5, 5], [2, 8]], dtype=float)
    base = run_topsis(m, [0.5, 0.5], [+1, -1])
    improved = m.copy()
    improved[:, 1] += 2                       # every ward improves on criterion 2
    after = run_topsis(improved, [0.5, 0.5], [+1, -1], base.reference)
    assert np.all(after.scores <= base.scores + 1e-12)
    assert after.scores.mean() < base.scores.mean()


def test_contributions_sum_to_one():
    m = [[10, 1, 3], [5, 5, 2], [0, 10, 1]]
    r = run_topsis(m, [0.4, 0.4, 0.2], [+1, -1, +1])
    c = contributions(r)
    assert c[0].sum() == pytest.approx(1.0)
    assert c[2].sum() == pytest.approx(0.0)   # the least-vulnerable ward itself


def test_topsis_rejects_bad_weights():
    with pytest.raises(ValueError):
        run_topsis([[1, 2]], [0, 0], [1, 1])


# ── Project data (real, public sources) ──────────────────────────────
@pytest.fixture(scope="module")
def wards():
    return read_wards()


def test_all_198_wards_with_boundaries(wards):
    assert len(wards) == 198
    assert wards["ward_no"].tolist() == list(range(1, 199))
    geo = read_geojson()
    assert {f["properties"]["Ward_Name"] for f in geo["features"]} == set(wards["Ward"])


def test_census_population_matches_official_figures(wards):
    pop = wards.set_index("ward_no")["Population"]
    # Census of India 2011 ward figures
    assert pop[1] == 34783 and pop[6] == 71855 and pop[10] == 36396 and pop[80] == 35228 and pop[196] == 45608
    assert 8.3e6 < pop.sum() < 8.6e6          # BBMP 2011 population ≈ 8.4 million


def test_indicators_in_plausible_ranges(wards):
    assert wards["LST_Day_C"].between(30, 45).all()
    assert wards["LST_Night_C"].between(15, 30).all()
    assert wards["Canopy_Pct"].between(0, 100).all()
    assert wards["Green_Cover"].between(0, 100).all()
    assert wards["Heat_Roof_Pct"].between(0, 100).all()
    assert wards["SCST_Pct"].between(0, 100).all()
    assert wards["Pop_Density"].median() > 5000


def test_vulnerability_class_sizes(wards):
    scored, _ = score_vulnerability(wards)
    counts = scored["VULN_CLASS"].value_counts()
    assert 10 <= counts["Very High"] <= 30         # ≈ top 10 %
    assert counts["Low"] > counts["Very High"]


def test_known_hotspots_rank_high(wards):
    scored, _ = score_vulnerability(wards)
    top20 = set(scored.nsmallest(20, "VULN_RANK")["Ward"])
    assert {"Padarayanapura", "Shivaji Nagar"} <= top20


def test_policy_simulation_reduces_scores(wards):
    scored, result = score_vulnerability(wards)
    sim = wards.copy()
    sim["Canopy_Pct"] = (sim["Canopy_Pct"] + 10).clip(upper=100)
    new = rescore(sim, result.reference)
    assert np.all(new <= scored["VULN_SCORE"].values + 1e-12)
    assert new.mean() < scored["VULN_SCORE"].mean()


# ── Machine-learning model ───────────────────────────────────────────
@pytest.fixture(scope="module")
def report(wards):
    return model.train(wards)


def test_model_beats_baseline_in_spatial_cv(report):
    sim = report.scores.set_index("Model").loc[report.sim_name]
    assert sim["MAE (°C)"] < report.baseline_mae
    assert sim["R²"] > 0.2
    assert sim["Safe for what-if"]


def test_trees_never_warm_any_ward(report, wards):
    mask = np.ones(len(wards), dtype=bool)
    after = model.plant_trees(report, wards, mask, 20)
    assert (after["LST_Day_C"] <= wards["LST_Day_C"] + 1e-9).all()
    assert (after["LST_Day_C"] < wards["LST_Day_C"]).mean() > 0.5
    assert (after["Canopy_Pct"] <= 100).all()


def test_tree_effect_is_physically_plausible(report):
    # Bengaluru summer studies: roughly 0.5–1.5 °C surface cooling per 10 pp of green/tree cover
    assert -1.5 < report.green_effect_per_10pp < -0.3


def test_trees_unmasked_wards_unchanged(report, wards):
    mask = (wards["ward_no"] == 1).values
    after = model.plant_trees(report, wards, mask, 15)
    assert after.loc[~mask, "LST_Day_C"].equals(wards.loc[~mask, "LST_Day_C"])


# ── Robustness ───────────────────────────────────────────────────────
def test_every_criterion_influences_ranking(wards):
    """Regression test: vector normalisation made temperature criteria inert (ρ = 1.000 when removed)."""
    loo = robustness.leave_one_out(wards, config.DEFAULT_WEIGHTS).set_index("Indicator removed")
    temp = loo.loc["Summer daytime surface temp", "Rank correlation with baseline"]
    assert temp < 0.99


def test_scst_does_not_drive_priorities(wards):
    loo = robustness.leave_one_out(wards, config.DEFAULT_WEIGHTS).set_index("Indicator removed")
    assert loo.loc["SC/ST population", "Top-20 wards unchanged"] >= 17


def test_entropy_weights_and_monte_carlo(wards):
    ew = robustness.entropy_weights(wards)
    assert sum(ew.values()) == pytest.approx(1.0)
    mc = robustness.monte_carlo(wards, config.DEFAULT_WEIGHTS, n=200)
    assert (mc["% of runs in top 20"] >= 90).sum() >= 3


def test_risk_matrix():
    assert combined_risk("GREEN", "Low") == "GREEN"
    assert combined_risk("RED", "Low") == "ORANGE"
    assert combined_risk("ORANGE", "Very High") == "RED"
    assert vulnerability_class(0.95) == "Very High"


def test_actions_are_deterministic(wards):
    scored, _ = score_vulnerability(wards)
    hazard = pd.DataFrame({"Ward": scored["Ward"], "HI_max": 50.0, "Hazard": "ORANGE"})
    today = add_today_risk(scored, hazard)
    top = today.iloc[0]
    assert top["RISK"] == "RED"
    assert ward_actions(top, today) == ward_actions(top, today)
    assert len(ward_actions(top, today)) >= 6


def test_history_loads():
    h = read_history()
    assert h["DATE"].min().year == 1991 and len(h) > 12000
    assert set(h["HAZARD"]) <= set(config.HAZARD_LEVELS)


def test_history_heat_index_uses_afternoon_humidity():
    h = read_history()
    assert (h["RH_AT_TMAX"] <= h["RH2M"] + 1e-9).all()       # afternoon RH below the daily mean
    assert h["HEAT_INDEX"].mean() < h["HEAT_INDEX_NAIVE"].mean()


def test_dewpoint_roundtrip():
    td = dewpoint_c(30, 50)
    assert 18 < td < 19                                      # psychrometric tables: ≈ 18.4 °C
    assert rh_at_tmax(30, 30, 50) == pytest.approx(50, abs=0.01)  # no diurnal range → RH unchanged
    assert rh_at_tmax(34, 22, 70) < 70


def test_long_term_series_shows_warming():
    lt = read_long_term()
    slope = np.polyfit(lt["YEAR"], lt["T_MEAN"], 1)[0] * 100
    assert len(lt) == 102 and slope > 0.3


# ── Weather parsing (offline, using the documented response shape) ───
def _fake_location(base_temp):
    times = pd.date_range("2026-04-20", periods=48, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
    temp = [base_temp + 8 * np.sin((i % 24 - 9) / 24 * 2 * np.pi) for i in range(48)]
    rh = [60 - 20 * np.sin((i % 24 - 9) / 24 * 2 * np.pi) for i in range(48)]
    return {"latitude": 12.9, "longitude": 77.6, "hourly": {
        "time": times, "temperature_2m": temp, "relative_humidity_2m": rh,
        "precipitation": [0.0] * 48, "wind_speed_10m": [10.0] * 48}}


def test_parse_multi_location_and_daily_peak():
    payload = [_fake_location(30), _fake_location(34)]
    hourly = parse_open_meteo(payload, ["A", "B"])
    daily = daily_from_hourly(hourly)
    assert len(daily) == 4
    a, b = daily[daily.Ward == "A"].iloc[0], daily[daily.Ward == "B"].iloc[0]
    assert b["HI_max"] > a["HI_max"]
    assert a["HI_max"] >= a["T_max"] - 3      # peak HI near peak temperature


def test_parse_single_location_object():
    hourly = parse_open_meteo(_fake_location(30), ["A"])
    assert hourly["Ward"].unique().tolist() == ["A"]


def test_climatology_fallback_shape():
    h = read_history()
    fb = climatology_fallback(h, ["A", "B"], pd.Timestamp("2026-04-20").date())
    assert len(fb) == 14
    # April is Bengaluru's hottest month: should be warmer than December
    dec = climatology_fallback(h, ["A"], pd.Timestamp("2026-12-20").date())
    assert fb["T_max"].mean() > dec["T_max"].mean()


def test_era5_shows_significant_warming():
    from scipy.stats import linregress
    h = read_history()
    a = h.groupby("YEAR").agg(tx=("T2M_MAX", "mean"), tn=("T2M_MIN", "mean"), n=("DATE", "count"))
    a = a[a["n"] >= 330]
    assert linregress(a.index, a["tx"]).slope > 0 and linregress(a.index, a["tx"]).pvalue < 0.05
    assert linregress(a.index, a["tn"]).slope > linregress(a.index, a["tx"]).slope   # nights warm faster


# ── Karnataka Heat Action Plan hazard rules ──────────────────────────
@pytest.mark.parametrize("anom, level", [(1.0, "GREEN"), (1.5, "YELLOW"), (3.0, "ORANGE"), (5.0, "ORANGE"), (5.1, "RED")])
def test_anomaly_levels(anom, level):
    assert hazard.level_from_anomaly(anom) == level


def test_persistence_rule():
    # a lone High day becomes Yellow; two in a row stay Orange; Extreme any day is Red
    assert hazard.apply_persistence(["GREEN", "ORANGE", "GREEN"]) == ["GREEN", "YELLOW", "GREEN"]
    assert hazard.apply_persistence(["ORANGE", "ORANGE", "YELLOW"]) == ["ORANGE", "ORANGE", "YELLOW"]
    assert hazard.apply_persistence(["GREEN", "RED", "GREEN"]) == ["GREEN", "RED", "GREEN"]


def test_warm_night_levels():
    assert hazard.level_from_night(20.0, 19.6, 20.0, 20.2) == "YELLOW"
    assert hazard.level_from_night(20.3, 19.6, 20.0, 20.2) == "RED"


def test_classify_takes_worst_indicator():
    h = read_history()
    normals = hazard.compute_normals(h)
    d = pd.DataFrame({"Ward": "A", "Date": [pd.Timestamp("2026-04-20").date()] * 1,
                      "T_max": [normals.loc[110, "tmax_normal"] + 5.5], "T_min": [10.0], "HI_max": [30.0]})
    out = hazard.classify(d, normals)
    assert out["Lvl_HI"][0] == "GREEN" and out["Lvl_Anom"][0] == "RED" and out["Hazard"][0] == "RED"


def test_actions_cite_karnataka_plan(wards):
    scored, _ = score_vulnerability(wards)
    today = add_today_risk(scored, pd.DataFrame({"Ward": scored["Ward"], "HI_max": 50.0, "Hazard": "RED"}))
    acts = ward_actions(today.iloc[0], today)
    assert all(len(a) == 4 and a[3] for a in acts)
    assert any("108" in a[2] for a in acts)


# ── Real Open-Meteo response (captured 29 Nov 2026) ──────────────────
FIXTURE = Path(__file__).parent / "fixtures" / "open_meteo_real_2026-11-29.json"


def test_parser_handles_real_api_response():
    payload = json.loads(FIXTURE.read_text())
    hourly = parse_open_meteo(payload, ["A", "B"])
    daily = daily_from_hourly(hourly)
    assert len(daily) == 4
    first = daily[(daily.Ward == "A")].iloc[0]
    assert first["T_max"] == 27.0 and first["T_min"] == 18.5
    assert first["Hazard"] == "GREEN"            # a mild November day in Bengaluru


def test_dewpoint_method_beats_naive_on_real_hourly_data():
    payload = json.loads(FIXTURE.read_text())
    hourly = parse_open_meteo(payload[:1], ["A"])
    hourly["Date"] = hourly["time"].dt.date
    for _, g in hourly.groupby("Date"):
        true_hi = g["HI"].max()
        tmax, tmin, rh = g["temp"].max(), g["temp"].min(), g["rh"].mean()
        dew = heat_index_c(tmax, rh_at_tmax(tmax, tmin, rh))
        naive = heat_index_c(tmax, rh)
        assert abs(dew - true_hi) < abs(naive - true_hi)


def test_off_season_only_heat_index_counts():
    """December: well above normal but outside the heat season → no alert (HAP Sec 1.7, 3.5)."""
    normals = hazard.compute_normals(read_history())
    d = pd.DataFrame({"Ward": "A", "Date": pd.date_range("2026-12-05", periods=3).date,
                      "T_max": [33.0] * 3, "T_min": [21.0] * 3, "HI_max": [30.0] * 3})
    out = hazard.classify(d, normals)
    assert (out["Lvl_Anom"] != "GREEN").all() and (out["Hazard"] == "GREEN").all()


def test_normals_match_imd_station_after_bias_correction():
    h = read_history()
    corrected = hazard.compute_normals(h)
    raw = hazard.compute_normals(h, bias_correct=False)
    dec = corrected.loc[335:365, "tmax_normal"].mean()
    assert dec == pytest.approx(config.IMD_NORMAL_TMAX[11], abs=0.4)
    assert (corrected["tmax_normal"] - raw["tmax_normal"]).mean() > 0.3   # ERA5 runs cool
