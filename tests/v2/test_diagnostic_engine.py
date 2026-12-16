"""Deterministic unit, bridge, and replay tests for the Stage 3 diagnostic engine."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.v2.anomaly_adapter import (
    AnomalyScoreResult,
    DirectAnomalyScorer,
    PersistentBridgeAnomalyScorer,
    SensorRangeValidator,
)
from src.v2.config import DATA_DIR, REPO_ROOT
from src.v2.diagnostics import DiagnosticConfig, DiagnosticEngine
from src.v2.telemetry import SENSOR_KEYS, TelemetryEvent


STAGE3_DIR = REPO_ROOT / "models" / "v2" / "stage3"


class FakeClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def step(self, dt: float = 1.0) -> float:
        self.t += dt
        return self.t


class StubRulPredictor:
    def __init__(self, rul_value: float = 120.0, fail: bool = False) -> None:
        self.rul_value = rul_value
        self.fail = fail

    def predict_one(self, reading):
        if self.fail:
            raise RuntimeError("Simulated ONNX failure")
        return SimpleNamespace(predicted_rul_cycles=float(self.rul_value))


class StubAnomalyScorer:
    def __init__(
        self,
        available: bool = True,
        score: float = 0.05,
        is_anomaly: bool = False,
        error_code: str | None = None,
    ) -> None:
        self.available = available
        self.score = score
        self.is_anomaly = is_anomaly
        self.error_code = error_code

    def score_one(self, reading) -> AnomalyScoreResult:
        return AnomalyScoreResult(
            available=self.available,
            score=self.score if self.available else None,
            threshold=-0.06920889,
            is_anomaly=self.is_anomaly if self.available else None,
            latency_ms=0.05,
            source="stub",
            error_code=self.error_code,
        )

    def close(self) -> None:
        return None


def _healthy_event(
    asset_id: str = "eng_1",
    cycle: int = 1,
    timestamp: float = 1_700_000_000.0,
    out_of_range_sensors: int = 0,
    sensor_override: dict[str, float] | None = None,
) -> TelemetryEvent:
    ranges = json.loads((STAGE3_DIR / "sensor_ranges_fd001.json").read_text(encoding="utf-8"))
    settings = {
        f"setting_{i}": (ranges[f"setting_{i}"]["min"] + ranges[f"setting_{i}"]["max"]) / 2.0
        for i in range(1, 4)
    }
    sensors = {
        k: (ranges[k]["min"] + ranges[k]["max"]) / 2.0
        for k in SENSOR_KEYS
    }
    for idx in range(out_of_range_sensors):
        s_key = f"sensor_{idx + 1}"
        sensors[s_key] = ranges[s_key]["max"] + 100.0
    if sensor_override:
        sensors.update(sensor_override)

    return TelemetryEvent(
        fleet_id="test_fleet",
        asset_id=asset_id,
        dataset_id="FD001_DEV_REPLAY",
        cycle=cycle,
        timestamp=timestamp,
        settings=settings,
        sensors=sensors,
        timestamp_source="synthetic_replay_clock",
    )


def test_deterministic_persistence_hysteresis_and_recovery():
    clock = FakeClock()
    rul = StubRulPredictor(rul_value=120.0)
    anom = StubAnomalyScorer(available=True, score=0.05, is_anomaly=False)
    validator = SensorRangeValidator(STAGE3_DIR / "sensor_ranges_fd001.json")
    cfg = DiagnosticConfig.from_json(STAGE3_DIR / "diagnostic_config.json")

    engine = DiagnosticEngine(rul, anom, validator, cfg, clock_fn=clock)

    # 1. Healthy start -> NORMAL
    e1 = engine.process_event(_healthy_event(cycle=1, timestamp=clock.t))
    assert e1.current_state == "NORMAL"

    # 2. Transient 1-cycle anomaly -> WATCH (does not escalate to WARNING)
    anom.is_anomaly = True
    anom.score = -0.09
    e2 = engine.process_event(_healthy_event(cycle=2, timestamp=clock.step()))
    assert e2.current_state == "WATCH"
    assert "TRANSIENT_ANOMALY_FLAG" in e2.reason_codes

    # 3. Duplicate cycle 2 must NOT advance anomaly streak or trigger WARNING
    e2_dup = engine.process_event(_healthy_event(cycle=2, timestamp=clock.t))
    assert e2_dup.disposition == "IGNORED_DUPLICATE"
    assert e2_dup.current_state == "WATCH"
    assert e2_dup.persistence_counters["anomaly_streak"] == 1

    # 4. Two more anomalies (total 3 consecutive) with high RUL -> contradictory WARNING
    e3 = engine.process_event(_healthy_event(cycle=3, timestamp=clock.step()))
    assert e3.current_state == "WATCH"
    e4 = engine.process_event(_healthy_event(cycle=4, timestamp=clock.step()))
    assert e4.current_state == "WARNING"
    assert "CONTRADICTORY_HIGH_RUL_PERSISTENT_ANOMALY" in e4.reason_codes

    # 5. Low RUL <= 20 for 2 cycles -> CRITICAL
    rul.rul_value = 18.0
    e5 = engine.process_event(_healthy_event(cycle=5, timestamp=clock.step()))
    assert e5.current_state == "WARNING"
    e6 = engine.process_event(_healthy_event(cycle=6, timestamp=clock.step()))
    assert e6.current_state == "CRITICAL"

    # 6. Hysteresis recovery: RUL=22 is <= 20+5 margin, so stays CRITICAL
    anom.is_anomaly = False
    anom.score = 0.05
    rul.rul_value = 22.0
    e7 = engine.process_event(_healthy_event(cycle=7, timestamp=clock.step()))
    assert e7.current_state == "CRITICAL"
    assert "HYSTERESIS_MARGIN_NOT_MET" in e7.reason_codes

    # 7. RUL=110 (> all +5 margins) for 3 clean cycles -> step down CRITICAL -> WARNING
    rul.rul_value = 110.0
    for c in (8, 9):
        step_ev = engine.process_event(_healthy_event(cycle=c, timestamp=clock.step()))
        assert step_ev.current_state == "CRITICAL"
    e10 = engine.process_event(_healthy_event(cycle=10, timestamp=clock.step()))
    assert e10.current_state == "WARNING"

    # 3 more clean cycles -> WATCH, 3 more -> NORMAL
    for c in range(11, 14):
        st = engine.process_event(_healthy_event(cycle=c, timestamp=clock.step())).current_state
    assert st == "WATCH"
    for c in range(14, 17):
        st = engine.process_event(_healthy_event(cycle=c, timestamp=clock.step())).current_state
    assert st == "NORMAL"


def test_unknown_on_invalid_stale_and_model_failure_and_recovery():
    clock = FakeClock()
    rul = StubRulPredictor(rul_value=120.0)
    anom = StubAnomalyScorer(available=True, score=0.05, is_anomaly=False)
    validator = SensorRangeValidator(STAGE3_DIR / "sensor_ranges_fd001.json")
    cfg = DiagnosticConfig.from_json(STAGE3_DIR / "diagnostic_config.json")
    engine = DiagnosticEngine(rul, anom, validator, cfg, clock_fn=clock)

    assert engine.process_event(_healthy_event(cycle=1, timestamp=clock.t)).current_state == "NORMAL"

    # Stale event -> UNKNOWN
    stale = engine.process_event(_healthy_event(cycle=2, timestamp=clock.t - 100.0))
    assert stale.current_state == "UNKNOWN"
    assert "STALE_TELEMETRY" in stale.reason_codes

    # Exit UNKNOWN requires 2 consecutive clean cycles (unknown_recovery_cycles=2)
    r1 = engine.process_event(_healthy_event(cycle=2, timestamp=clock.step()))
    assert r1.current_state == "UNKNOWN"
    assert "RECOVERING_FROM_UNKNOWN" in r1.reason_codes
    r2 = engine.process_event(_healthy_event(cycle=3, timestamp=clock.step()))
    assert r2.current_state == "NORMAL"
    assert "RECOVERED_FROM_UNKNOWN" in r2.reason_codes

    # RUL failure -> UNKNOWN
    rul.fail = True
    f1 = engine.process_event(_healthy_event(cycle=4, timestamp=clock.step()))
    assert f1.current_state == "UNKNOWN"
    assert "RUL_INFERENCE_FAILED" in f1.reason_codes

    # DirectAnomalyScorer in .venv-v2 reports incompatibility cleanly -> UNKNOWN
    rul.fail = False
    direct = DirectAnomalyScorer()
    engine2 = DiagnosticEngine(rul, direct, validator, cfg, clock_fn=clock)
    out2 = engine2.process_event(_healthy_event(cycle=1, timestamp=clock.t))
    assert out2.current_state == "UNKNOWN"
    assert out2.anomaly_available is False


def test_atomic_eviction_and_reset_clears_fsm_and_history():
    clock = FakeClock()
    rul = StubRulPredictor(rul_value=15.0)
    anom = StubAnomalyScorer(available=True, score=-0.1, is_anomaly=True)
    validator = SensorRangeValidator(STAGE3_DIR / "sensor_ranges_fd001.json")
    cfg = DiagnosticConfig(max_engines=1, critical_persistence=2)
    engine = DiagnosticEngine(rul, anom, validator, cfg, clock_fn=clock)

    engine.process_event(_healthy_event(asset_id="eng_1", cycle=1, timestamp=clock.t))
    e2 = engine.process_event(_healthy_event(asset_id="eng_1", cycle=2, timestamp=clock.step()))
    assert e2.current_state == "CRITICAL"
    key1 = ("test_fleet", "eng_1", "FD001_DEV_REPLAY")
    assert len(engine.get_rul_history(key1)) == 2

    # Ingesting eng_2 evicts eng_1 completely (buffer + FSM + RUL history + counters)
    e_other = engine.process_event(_healthy_event(asset_id="eng_2", cycle=1, timestamp=clock.step()))
    assert e_other.evicted_engines == [list(key1)]
    assert engine.get_state(key1) == "UNKNOWN"
    assert engine.get_counters(key1) == {}
    assert engine.get_rul_history(key1) == []

    # Re-introducing eng_1 starts fresh (cannot jump directly to CRITICAL on 1st cycle)
    rul.rul_value = 15.0
    e_re = engine.process_event(_healthy_event(asset_id="eng_1", cycle=1, timestamp=clock.step()))
    assert e_re.current_state == "WATCH"


def test_persistent_bridge_handles_timeout_and_crash_gracefully(tmp_path):
    """Verify bridge protocol, request_id correlation, timeout, and crash recovery."""
    fake_worker = tmp_path / "fake_worker.py"
    fake_worker.write_text(
        (
            "import json, sys, time\n"
            "sys.stdout.write(json.dumps({'status': 'ready', 'threshold': -0.05, 'features': ['sensor_1']}) + '\\n')\n"
            "sys.stdout.flush()\n"
            "for line in sys.stdin:\n"
            "    req = json.loads(line)\n"
            "    if req.get('command') == 'shutdown':\n"
            "        sys.stdout.write(json.dumps({'request_id': req['request_id'], 'ok': True}) + '\\n')\n"
            "        sys.stdout.flush()\n"
            "        break\n"
            "    val = req['readings'][0]['sensor_1']\n"
            "    if val == -999.0:\n"
            "        time.sleep(1.5)\n"
            "    elif val == -888.0:\n"
            "        sys.exit(2)\n"
            "    sys.stdout.write(json.dumps({'request_id': req['request_id'], 'ok': True, 'scores': [0.1], 'is_anomaly': [False], 'threshold': -0.05}) + '\\n')\n"
            "    sys.stdout.flush()\n"
        ),
        encoding="utf-8",
    )

    with PersistentBridgeAnomalyScorer(
        python_executable=Path(sys.executable),
        worker_script=fake_worker,
        model_path=fake_worker,  # dummy existing path
        startup_timeout_sec=5.0,
        request_timeout_sec=0.3,
    ) as bridge:
        assert bridge.available is True
        ok = bridge.score_one({"sensor_1": 1.0})
        assert ok.available is True
        assert ok.is_anomaly is False

        timed_out = bridge.score_one({"sensor_1": -999.0})
        assert timed_out.available is False
        assert timed_out.error_code == "BRIDGE_TIMEOUT"

    # Crash scenario
    with PersistentBridgeAnomalyScorer(
        python_executable=Path(sys.executable),
        worker_script=fake_worker,
        model_path=fake_worker,
        startup_timeout_sec=5.0,
        request_timeout_sec=1.0,
    ) as bridge2:
        crashed = bridge2.score_one({"sensor_1": -888.0})
        assert crashed.available is False
        assert crashed.error_code in {"BRIDGE_CRASHED", "BRIDGE_PROTOCOL_OR_VALUE_ERROR"}


@pytest.mark.skipif(
    not (DATA_DIR / "train_FD001.txt").exists(),
    reason="FD001 dataset required for repeatable replay integration test.",
)
def test_integration_repeatable_replay_and_live_bridge(tmp_path):
    from src.v2.replay import run_replay_demonstration

    r1 = run_replay_demonstration(rate_hz=0.0, use_anomaly_bridge=True, reports_dir=tmp_path / "run1")
    r2 = run_replay_demonstration(rate_hz=0.0, use_anomaly_bridge=True, reports_dir=tmp_path / "run2")

    assert r1["development_replay_units"] == r2["development_replay_units"]
    for s1, s2 in zip(r1["scenarios"], r2["scenarios"]):
        assert s1["scenario"] == s2["scenario"]
        if "state_sequence" in s1:
            assert s1["state_sequence"] == s2["state_sequence"]
        if "states_observed" in s1:
            assert s1["states_observed"] == s2["states_observed"]
        if "final_state" in s1:
            assert s1["final_state"] == s2["final_state"]
