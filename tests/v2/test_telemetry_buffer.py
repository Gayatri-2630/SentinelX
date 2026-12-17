"""Unit tests for sequential telemetry schema, ordering, capacity, and rolling features."""

from __future__ import annotations

import pytest

from src.v2.telemetry import SENSOR_KEYS, SETTING_KEYS, SequentialTelemetryBuffer, TelemetryEvent


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t


def _make_event(
    asset_id: str = "eng_1",
    cycle: int = 1,
    timestamp: float = 1000.0,
    sensor4: float = 1400.0,
    fleet_id: str = "fleet_a",
    dataset_id: str = "FD001_DEV_REPLAY",
) -> TelemetryEvent:
    settings = {"setting_1": 0.0, "setting_2": 0.0, "setting_3": 100.0}
    sensors = {k: 10.0 for k in SENSOR_KEYS}
    sensors["sensor_4"] = sensor4
    return TelemetryEvent(
        fleet_id=fleet_id,
        asset_id=asset_id,
        dataset_id=dataset_id,
        cycle=cycle,
        timestamp=timestamp,
        settings=settings,
        sensors=sensors,
        timestamp_source="synthetic_replay_clock",
    )


def test_schema_validation_rejects_invalid_and_non_finite():
    clock = FakeClock(1000.0)
    buf = SequentialTelemetryBuffer(clock_fn=clock)

    bad_cycle = _make_event(cycle=0, timestamp=1000.0)
    res1 = buf.ingest(bad_cycle)
    assert res1.accepted is False
    assert res1.disposition == "REJECTED_INVALID_TELEMETRY"

    nan_ev = _make_event(cycle=1, timestamp=1000.0, sensor4=float("nan"))
    res2 = buf.ingest(nan_ev)
    assert res2.accepted is False
    assert res2.disposition == "REJECTED_INVALID_TELEMETRY"
    assert buf.active_engine_count == 0


def test_duplicate_conflicting_out_of_order_non_monotonic_and_future():
    clock = FakeClock(1000.0)
    buf = SequentialTelemetryBuffer(
        max_staleness_sec=30.0,
        max_future_skew_sec=5.0,
        max_cycle_gap=3,
        clock_fn=clock,
    )

    assert buf.ingest(_make_event(cycle=1, timestamp=999.0, sensor4=1400.0)).disposition == "ACCEPTED"
    assert buf.ingest(_make_event(cycle=2, timestamp=1000.0, sensor4=1410.0)).disposition == "ACCEPTED"

    # Exact duplicate
    r_dup = buf.ingest(_make_event(cycle=2, timestamp=1000.0, sensor4=1410.0))
    assert r_dup.accepted is False
    assert r_dup.disposition == "IGNORED_DUPLICATE"

    # Conflicting duplicate (same cycle, different sensor value)
    r_cdup = buf.ingest(_make_event(cycle=2, timestamp=1000.0, sensor4=1499.0))
    assert r_cdup.accepted is False
    assert r_cdup.disposition == "REJECTED_CONFLICTING_DUPLICATE"

    # Out-of-order cycle
    r_ooo = buf.ingest(_make_event(cycle=1, timestamp=1000.0, sensor4=1400.0))
    assert r_ooo.accepted is False
    assert r_ooo.disposition == "REJECTED_OUT_OF_ORDER"

    # Non-monotonic timestamp on advancing cycle
    r_nm = buf.ingest(_make_event(cycle=3, timestamp=998.0, sensor4=1415.0))
    assert r_nm.accepted is False
    assert r_nm.disposition == "REJECTED_NON_MONOTONIC_TIMESTAMP"

    # Future timestamp beyond skew
    r_fut = buf.ingest(_make_event(cycle=3, timestamp=1010.0, sensor4=1415.0))
    assert r_fut.accepted is False
    assert r_fut.disposition == "REJECTED_FUTURE_TIMESTAMP"

    # Stale timestamp
    r_stale = buf.ingest(_make_event(cycle=3, timestamp=960.0, sensor4=1415.0))
    assert r_stale.accepted is False
    assert r_stale.disposition == "REJECTED_STALE_TELEMETRY"

    # Buffer window still has only the 2 valid cycles
    win = buf.get_window(("fleet_a", "eng_1", "FD001_DEV_REPLAY"))
    assert len(win) == 2
    assert [w["cycle"] for w in win] == [1.0, 2.0]
    assert win[1]["sensor_4"] == 1410.0

    # Excessive cycle gap resets rolling buffer before appending cycle 10
    clock.t = 1005.0
    r_gap = buf.ingest(_make_event(cycle=10, timestamp=1005.0, sensor4=1425.0))
    assert r_gap.accepted is True
    assert r_gap.disposition == "ACCEPTED_CYCLE_GAP_RESET"
    assert r_gap.excessive_cycle_gap is True
    assert r_gap.window_length == 1


def test_bounded_lru_eviction_engine_isolation_and_rolling_features():
    clock = FakeClock(1000.0)
    buf = SequentialTelemetryBuffer(max_engines=2, max_window_cycles=3, clock_fn=clock)

    assert buf.ingest(_make_event(asset_id="e1", cycle=1, timestamp=1000.0, sensor4=100.0)).evicted_engines == []
    assert buf.ingest(_make_event(asset_id="e2", cycle=1, timestamp=1000.0, sensor4=200.0)).evicted_engines == []
    # Touch e1 so e2 becomes LRU
    buf.ingest(_make_event(asset_id="e1", cycle=2, timestamp=1000.0, sensor4=110.0))
    buf.ingest(_make_event(asset_id="e1", cycle=3, timestamp=1000.0, sensor4=120.0))
    r4 = buf.ingest(_make_event(asset_id="e1", cycle=4, timestamp=1000.0, sensor4=130.0))
    assert r4.window_length == 3
    assert r4.rolling_features["sensor_4_rollmean"] == pytest.approx(120.0)

    # Adding e3 must evict LRU engine e2
    r_e3 = buf.ingest(_make_event(asset_id="e3", cycle=1, timestamp=1000.0, sensor4=300.0))
    assert r_e3.evicted_engines == [("fleet_a", "e2", "FD001_DEV_REPLAY")]
    assert buf.active_engine_count == 2
    assert buf.get_window(("fleet_a", "e2", "FD001_DEV_REPLAY")) == []

    # Explicit reset clears engine cleanly
    assert buf.reset_engine(("fleet_a", "e1", "FD001_DEV_REPLAY")) is True
    assert buf.active_engine_count == 1
