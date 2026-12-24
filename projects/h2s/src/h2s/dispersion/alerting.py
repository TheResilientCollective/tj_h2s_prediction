"""Pure helpers for the Gaussian forward forecast and its Slack alert.

Kept free of Dagster so they can be unit-tested directly.

Two problems these guard against (Dec 2026):

1. The 15-min met file (``modeldata_forecast_15min``) holds the PAST 24 h as
   well as the next 24 h (``past_minutely_15=96`` in the OpenMeteo pull). The
   forward forecasts used ``fc_df["time"].min()`` as their start, so a "24 h
   forecast" was really the last 24 h, and the alert's "next 6 h" window was
   18–24 h in the past. ``forecast_start`` starts the run at the current time.

2. A channel Q field from the weekly calibration can drive the detailed model
   to physically impossible sensor values (millions of ppb). Nothing checked
   the output, and the alert takes the max across models, so one broken model
   posted CRITICAL. ``SENSOR_PPB_CEILING`` marks a forecast as implausible so
   it is dropped instead of alerted on.
"""

from __future__ import annotations

from typing import Iterable

import pandas as pd

# Highest measured H2S in the record is ~394 ppb (NESTOR-BES, 2026-03-13).
# A sensor forecast above this ceiling is a model fault, not a hazard.
SENSOR_PPB_CEILING: float = 2000.0


def forecast_start(
    met_times: Iterable,
    now: pd.Timestamp | None = None,
    cadence_minutes: int = 15,
) -> pd.Timestamp:
    """Start time for a forward run: the current time, floored to the cadence.

    Clamped to the span of the met data so the run always has met rows.
    The returned timestamp keeps the met data's timezone.
    """
    times = pd.to_datetime(pd.Series(list(met_times)))
    if times.empty:
        raise ValueError("no met times")
    t_min, t_max = times.min(), times.max()
    if now is None:
        now = pd.Timestamp.now(tz="UTC")
    now = pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    if t_min.tzinfo is not None:
        now = now.tz_convert(t_min.tzinfo)
    start = now.floor(f"{cadence_minutes}min")
    return min(max(start, t_min), t_max)


def forecast_peak_ppb(forecast: dict) -> float:
    """Highest predicted ppb across all sensors in a forecast JSON payload."""
    peak = 0.0
    for series in forecast.get("timeseries", {}).values():
        for entry in series:
            v = entry.get("predicted_ppb")
            if v is not None and v == v and v > peak:  # skip None / NaN
                peak = float(v)
    return peak


def is_plausible(peak_ppb: float, ceiling: float = SENSOR_PPB_CEILING) -> bool:
    return peak_ppb <= ceiling


def select_alert_crossings(
    forecasts: dict[str, dict],
    now: pd.Timestamp,
    lookahead_hours: float,
    watch_ppb: float,
    critical_ppb: float,
    ceiling: float = SENSOR_PPB_CEILING,
    grace_minutes: int = 15,
) -> tuple[list[dict], dict[str, float]]:
    """Threshold crossings in ``[now - grace, now + lookahead]``.

    For each (sensor, time) the max ppb across plausible models is kept.
    A model whose peak in that window exceeds ``ceiling`` is rejected as a
    whole and returned in the second element as ``{label: peak_ppb}``.
    """
    now = pd.Timestamp(now)
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    window_start = now - pd.Timedelta(minutes=grace_minutes)
    window_end = now + pd.Timedelta(hours=lookahead_hours)

    in_window: dict[str, list[tuple[str, str, float]]] = {}
    for label, forecast in forecasts.items():
        rows = []
        for sensor_name, series in forecast.get("timeseries", {}).items():
            for entry in series:
                t = pd.to_datetime(entry["time"], utc=True)
                if t < window_start or t > window_end:
                    continue
                ppb = entry.get("predicted_ppb") or 0.0
                if ppb != ppb:  # NaN
                    ppb = 0.0
                rows.append((sensor_name, entry["time"], float(ppb)))
        in_window[label] = rows

    rejected: dict[str, float] = {}
    merged: dict[tuple[str, str], dict] = {}
    for label, rows in in_window.items():
        peak = max((r[2] for r in rows), default=0.0)
        if not is_plausible(peak, ceiling):
            rejected[label] = peak
            continue
        for sensor_name, time_str, ppb in rows:
            key = (sensor_name, time_str)
            if key not in merged or ppb > merged[key]["predicted_ppb"]:
                merged[key] = {"predicted_ppb": ppb, "model": label}

    alerts = []
    for (sensor_name, time_str), data in merged.items():
        ppb = data["predicted_ppb"]
        if ppb >= critical_ppb:
            tier = "CRITICAL"
        elif ppb >= watch_ppb:
            tier = "WATCH"
        else:
            continue
        alerts.append({"tier": tier, "sensor": sensor_name, "time": time_str,
                       "predicted_ppb": ppb, "model": data["model"]})
    alerts.sort(key=lambda a: -a["predicted_ppb"])
    return alerts, rejected
