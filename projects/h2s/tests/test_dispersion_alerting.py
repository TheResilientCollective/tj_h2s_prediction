"""Tests for the dispersion forward-forecast start time and alert window.

Reproduces the Dec 2026 false CRITICAL alerts: forecasts that started 24 h in
the past (so "next 6h" showed yesterday's hours) and a detailed model that
returned millions of ppb.
"""

import pandas as pd
import pytest

from h2s.dispersion.alerting import (
    SENSOR_PPB_CEILING,
    forecast_peak_ppb,
    forecast_start,
    select_alert_crossings,
)

NOW = pd.Timestamp("2026-12-17 19:07:00", tz="UTC")  # 11:07 PST, Dec 17


def _met_times():
    # Mirrors modeldata_forecast_15min: past 24 h + next 24 h at 15-min.
    return pd.date_range(
        NOW.floor("15min") - pd.Timedelta(hours=24),
        NOW.floor("15min") + pd.Timedelta(hours=24),
        freq="15min",
    ).tz_convert("America/Los_Angeles")


def _forecast(start, values, sensor="NESTOR - BES", cadence_min=15):
    times = pd.date_range(start, periods=len(values), freq=f"{cadence_min}min")
    return {
        "emission_rates_g_s": {"east": 7.32, "west": 4.86, "south": 12.87},
        "metadata": {"start_time": str(times[0])},
        "timeseries": {
            sensor: [{"time": str(t), "predicted_ppb": v} for t, v in zip(times, values)]
        },
    }


# --- forecast_start ---------------------------------------------------------

def test_forecast_start_is_now_not_first_met_row():
    times = _met_times()
    start = forecast_start(times, now=NOW, cadence_minutes=15)
    assert start == NOW.floor("15min")
    assert start > times.min() + pd.Timedelta(hours=23)  # old code returned times.min()
    assert str(start.tz) == "America/Los_Angeles"


def test_forecast_start_clamped_to_met_span():
    times = _met_times()
    assert forecast_start(times, now=NOW - pd.Timedelta(days=3)) == times.min()
    assert forecast_start(times, now=NOW + pd.Timedelta(days=3)) == times.max()


def test_forecast_start_rejects_empty():
    with pytest.raises(ValueError):
        forecast_start([], now=NOW)


# --- select_alert_crossings: time window ------------------------------------

def test_hours_from_yesterday_never_alert():
    # A forecast that (like the old code) begins 24 h ago with a CRITICAL value
    # in its first 6 h must not alert: those hours are in the past.
    stale = _forecast(NOW - pd.Timedelta(hours=24), [150.0] * 24)
    alerts, rejected = select_alert_crossings(
        {"coarse": stale}, now=NOW, lookahead_hours=6, watch_ppb=30, critical_ppb=100)
    assert alerts == []
    assert rejected == {}


def test_crossing_in_next_six_hours_alerts():
    fc = _forecast(NOW.floor("15min"), [5.0, 40.0, 150.0] + [1.0] * 30)
    alerts, _ = select_alert_crossings(
        {"coarse": fc}, now=NOW, lookahead_hours=6, watch_ppb=30, critical_ppb=100)
    assert [a["tier"] for a in alerts] == ["CRITICAL", "WATCH"]
    assert alerts[0]["predicted_ppb"] == 150.0


def test_crossing_beyond_lookahead_ignored():
    vals = [1.0] * 28 + [150.0]  # 7 h out at 15-min cadence
    fc = _forecast(NOW.floor("15min"), vals)
    alerts, _ = select_alert_crossings(
        {"coarse": fc}, now=NOW, lookahead_hours=6, watch_ppb=30, critical_ppb=100)
    assert alerts == []


# --- select_alert_crossings: plausibility -----------------------------------

def test_implausible_model_rejected_and_sane_model_kept():
    # Dec 17 12:20 MST post: detailed model said 6,281,392 ppb at Nestor.
    broken = _forecast(NOW.floor("15min"), [6_281_392.0, 4_384_038.0] + [0.0] * 20)
    sane = _forecast(NOW.floor("15min"), [3.7, 45.0] + [1.0] * 20)
    alerts, rejected = select_alert_crossings(
        {"coarse": sane, "detailed": broken},
        now=NOW, lookahead_hours=6, watch_ppb=30, critical_ppb=100)
    assert set(rejected) == {"detailed"}
    assert rejected["detailed"] == pytest.approx(6_281_392.0)
    assert len(alerts) == 1
    assert alerts[0]["tier"] == "WATCH" and alerts[0]["model"] == "coarse"


def test_all_models_implausible_gives_no_alert():
    broken = _forecast(NOW.floor("15min"), [SENSOR_PPB_CEILING * 10] * 4)
    alerts, rejected = select_alert_crossings(
        {"detailed": broken}, now=NOW, lookahead_hours=6, watch_ppb=30, critical_ppb=100)
    assert alerts == []
    assert "detailed" in rejected


def test_real_severe_event_still_alerts():
    # Record measured event was ~394 ppb; that level must still go CRITICAL.
    fc = _forecast(NOW.floor("15min"), [394.0] + [1.0] * 10)
    alerts, rejected = select_alert_crossings(
        {"detailed": fc}, now=NOW, lookahead_hours=6, watch_ppb=30, critical_ppb=100)
    assert rejected == {}
    assert alerts[0]["tier"] == "CRITICAL"


def test_none_and_nan_values_ignored():
    fc = _forecast(NOW.floor("15min"), [None, float("nan"), 2.0])
    assert forecast_peak_ppb(fc) == 2.0
    alerts, rejected = select_alert_crossings(
        {"coarse": fc}, now=NOW, lookahead_hours=6, watch_ppb=30, critical_ppb=100)
    assert alerts == [] and rejected == {}
