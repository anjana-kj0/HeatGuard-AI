"""Smoke-test every page with Streamlit's headless AppTest (no browser needed)."""
import json
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

PAGES = {
    "views/home.py": "City Command Center",
    "views/forecast.py": "Heat Forecast",
    "views/map.py": "Heat-Risk Map",
    "views/ranking.py": "Vulnerability Ranking",
    "views/actions.py": "Heat Action Plan",
    "views/explain.py": "Explain a Ward",
    "views/history.py": "Climate History",
    "views/method.py": "Method & Data",
    "views/model.py": "Heat Model",
    "views/robustness.py": "Robustness Check",
}


def _run(page: str, simulated: bool):
    at = AppTest.from_file("heatguardai.py", default_timeout=60)
    at.run()
    if simulated:
        at.sidebar.radio(key="scenario").set_value("Simulated heatwave").run()
    at.switch_page(page).run()
    return at


@pytest.mark.parametrize("simulated", [False, True])
@pytest.mark.parametrize("page", PAGES)
def test_page_runs_without_errors(page, simulated):
    at = _run(page, simulated)
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert PAGES[page] in at.title[0].value   # the right page actually ran


def test_simulated_heatwave_produces_severe_wards():
    at = _run("views/home.py", simulated=True)  # default simulated HI 48 °C → ORANGE hazard
    ctx = at.session_state["_ctx"]
    assert ctx.city_hazard == "ORANGE"
    assert (ctx.wards["RISK"] == "RED").sum() == (ctx.wards["VULN_CLASS"] == "Very High").sum()


def test_weight_change_rescores_everything():
    at = _run("views/ranking.py", simulated=False)
    before = at.session_state["_ctx"].wards.set_index("Ward")["VULN_SCORE"].copy()
    at.slider(key="w_Pop_Density").set_value(0).run()
    after = at.session_state["_ctx"].wards.set_index("Ward")["VULN_SCORE"]
    assert at.session_state["weights"]["Pop_Density"] == 0
    assert not after.equals(before)


def test_map_policy_simulation_runs():
    at = _run("views/map.py", simulated=True)
    at.slider[1].set_value(20).run()   # first page slider: green cover (slider[0] is the sidebar HI)
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert any("surface temp" in l.lower() for l in labels)


def test_explain_counterfactual_lowers_score():
    at = _run("views/explain.py", simulated=False)
    at.slider(key="cf_green").set_value(30).run()
    at.slider(key="cf_roof").set_value(20).run()
    assert not at.exception
    new = [m for m in at.metric if m.label == "New vulnerability score"][0]
    assert new.delta.startswith("-")


class _FakeResponse:
    """Replays the real Open-Meteo response captured on 29 Nov 2026 for however many points are requested."""
    def __init__(self, n):
        real = json.loads((Path(__file__).parent / "fixtures" / "open_meteo_real_2026-11-29.json").read_text())
        self._data = [real[i % len(real)] for i in range(n)]

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def test_live_forecast_path_end_to_end(monkeypatch):
    import heatguard.weather as weather
    calls = []

    def fake_get(url, params, timeout):
        calls.append(params)
        return _FakeResponse(len(params["latitude"].split(",")))

    st.cache_data.clear()
    monkeypatch.setattr(weather.requests, "get", fake_get)
    try:
        at = AppTest.from_file("heatguardai.py", default_timeout=120)
        at.run()
        at.switch_page("views/forecast.py").run()
        assert not at.exception
        ctx = at.session_state["_ctx"]
        assert ctx.forecast["live"] is True
        assert len(calls) == 1 and len(calls[0]["latitude"].split(",")) < 60   # wards share grid points
        assert set(ctx.forecast["daily"]["Ward"]) == set(ctx.wards["Ward"])
        assert {"Tmax_Anom", "Lvl_Night", "Hazard"} <= set(ctx.forecast["daily"].columns)
        assert any("Live" in s.value or "live" in s.value for s in at.success)
    finally:
        st.cache_data.clear()
