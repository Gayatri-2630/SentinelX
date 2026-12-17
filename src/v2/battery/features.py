"""Causal features: only samples in the first 600 seconds of discharge."""
from __future__ import annotations

import numpy as np

WINDOW_SECONDS = 600.0
MIN_COVERAGE_SECONDS = 570.0
REFERENCE_AH = 1.1
FEATURES = (
    "cycle", "voltage_start", "voltage_last", "voltage_delta",
    "voltage_mean", "voltage_std", "voltage_min", "voltage_slope",
    "current_abs_mean", "current_std", "partial_ah", "partial_wh",
)

def extract(cycle: int, t, voltage, current) -> dict[str, float]:
    """Extract early-window features; caller supplies discharge-relative timestamps.

    No interpolation using samples beyond the window. A minimum of 570 s of
    coverage accommodates logging cadence; the observation is available at 600 s.
    Current is signed (negative for discharge).
    """
    if isinstance(cycle, bool) or not isinstance(cycle, (int, np.integer)) or cycle < 1:
        raise ValueError("invalid_cycle")
    t, v, i = [np.asarray(x, dtype=np.float64) for x in (t, voltage, current)]
    if any(x.ndim != 1 for x in (t, v, i)) or not (len(t) == len(v) == len(i)) or not len(t):
        raise ValueError("invalid_shape")
    # Check timestamps before masking; never use later voltage/current values.
    if not np.isfinite(t).all() or t[0] != 0 or (np.diff(t) <= 0).any():
        raise ValueError("invalid_time")
    mask = t <= WINDOW_SECONDS
    t, v, i = t[mask], v[mask], i[mask]
    if len(t) < 5 or t[-1] < MIN_COVERAGE_SECONDS:
        raise ValueError("insufficient_early_window")
    if (np.diff(t) > 120).any():
        raise ValueError("sparse_early_window")
    if not np.isfinite(v).all() or not np.isfinite(i).all():
        raise ValueError("nonfinite_telemetry")
    if (v <= 0).any() or (i >= -0.05).any():
        raise ValueError("invalid_discharge_telemetry")
    dt = t - t.mean()
    slope = float(np.dot(dt, v-v.mean()) / np.dot(dt, dt))
    vals = (cycle, v[0], v[-1], v[-1]-v[0], v.mean(), v.std(), v.min(), slope,
            np.abs(i).mean(), i.std(), np.trapezoid(-i,t)/3600,
            np.trapezoid(-i*v,t)/3600)
    return dict(zip(FEATURES, map(float, vals), strict=True))

def matrix(rows):
    """Explicit feature allowlist; measured capacity and labels cannot enter X."""
    x = np.asarray([[r[k] for k in FEATURES] for r in rows], dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(FEATURES) or not np.isfinite(x).all():
        raise ValueError("invalid_feature_matrix")
    return x
