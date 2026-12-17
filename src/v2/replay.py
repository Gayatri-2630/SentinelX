"""Reproducible FD001 development-replay CLI and synthetic diagnostic scenarios.

Uses ONLY the 10 mutually held-out DEVELOPMENT REPLAY engines (present in Stage 1
validation AND Isolation Forest validation, never official test_FD001.txt and never
Isolation Forest reserved final_test_units) plus clearly labeled synthetic fault-injection
scenarios.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from src.v2.anomaly_adapter import (
    DirectAnomalyScorer,
    PersistentBridgeAnomalyScorer,
    SensorRangeValidator,
)
from src.v2.config import ARTIFACTS_DIR, REPO_ROOT
from src.v2.data import load_fd001_training, load_split_manifest
from src.v2.diagnostics import DiagnosticConfig, DiagnosticEngine, DiagnosticEvent
from src.v2.edge_runtime import EdgeOnnxRulPredictor
from src.v2.telemetry import SENSOR_KEYS, SETTING_KEYS, TelemetryEvent


STAGE2_ARTIFACTS = REPO_ROOT / "models" / "v2" / "stage2"
STAGE3_ARTIFACTS = REPO_ROOT / "models" / "v2" / "stage3"
STAGE3_REPORTS = REPO_ROOT / "reports" / "v2" / "stage3"

# Verified intersection of Stage 1 val_units (20) and Isolation Forest validation_units (20);
# 0 overlap with anomaly final_test_units or training sets.
DEVELOPMENT_REPLAY_UNITS = [1, 5, 11, 34, 40, 46, 54, 74, 81, 84]


class InjectableClock:
    """Deterministic injectable clock for reproducible replay timestamps."""

    def __init__(self, start_epoch: float = 1_700_000_000.0) -> None:
        self.current = float(start_epoch)

    def __call__(self) -> float:
        return self.current

    def advance(self, seconds: float) -> float:
        self.current += float(seconds)
        return self.current


def _row_to_event(
    row: dict[str, Any],
    timestamp: float,
    fleet_id: str = "dev_fleet",
    asset_id: str | None = None,
    dataset_id: str = "FD001_DEV_REPLAY",
    timestamp_source: str = "synthetic_replay_clock",
) -> TelemetryEvent:
    unit_id = asset_id or f"fd001_engine_{int(row['unit']):03d}"
    return TelemetryEvent(
        fleet_id=fleet_id,
        asset_id=unit_id,
        dataset_id=dataset_id,
        cycle=int(row["cycle"]),
        timestamp=float(timestamp),
        settings={k: float(row[k]) for k in SETTING_KEYS},
        sensors={k: float(row[k]) for k in SENSOR_KEYS},
        timestamp_source=timestamp_source,
    )


def _create_default_edge_predictor() -> EdgeOnnxRulPredictor:
    selection = json.loads((STAGE2_ARTIFACTS / "selection_manifest.json").read_text(encoding="utf-8"))
    return EdgeOnnxRulPredictor(
        onnx_path=REPO_ROOT / selection["selected_onnx_path"],
        edge_preprocessor_path=STAGE3_ARTIFACTS / "edge_preprocessor.json",
        model_format=f"{selection['selected_runtime']}_edge",
    )


def run_replay_demonstration(
    rate_hz: float = 0.0,
    use_anomaly_bridge: bool = True,
    reports_dir: Path = STAGE3_REPORTS,
) -> dict[str, Any]:
    """Execute all 8 diagnostic replay scenarios and write structured logs."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    sleep_sec = (1.0 / rate_hz) if rate_hz > 0.0 else 0.0

    # Verify development replay partition is disjoint from Stage 1 training & test_FD001.
    manifest = load_split_manifest(ARTIFACTS_DIR / "split_manifest.json")
    assert set(DEVELOPMENT_REPLAY_UNITS).issubset(set(manifest["val_units"]))
    assert set(DEVELOPMENT_REPLAY_UNITS).isdisjoint(set(manifest["train_units"]))

    df = load_fd001_training()
    dev_df = df[df["unit"].isin(DEVELOPMENT_REPLAY_UNITS)].sort_values(["unit", "cycle"])
    unit1_rows = dev_df[dev_df["unit"] == 1].to_dict(orient="records")
    unit5_rows = dev_df[dev_df["unit"] == 5].to_dict(orient="records")
    unit11_rows = dev_df[dev_df["unit"] == 11].to_dict(orient="records")

    cfg = DiagnosticConfig.from_json(STAGE3_ARTIFACTS / "diagnostic_config.json")
    rul_predictor = _create_default_edge_predictor()
    range_validator = SensorRangeValidator(STAGE3_ARTIFACTS / "sensor_ranges_fd001.json")

    if use_anomaly_bridge:
        scorer: Any = PersistentBridgeAnomalyScorer()
        if not scorer.available:
            raise RuntimeError(f"Anomaly bridge unavailable: {scorer.startup_error}")
    else:
        scorer = DirectAnomalyScorer()

    all_events_log: list[dict[str, Any]] = []
    scenario_summaries: list[dict[str, Any]] = []

    def _run_step(
        engine: DiagnosticEngine,
        scenario: str,
        label: str,
        event: TelemetryEvent,
        clock: InjectableClock,
        step_sec: float = 1.0,
    ) -> DiagnosticEvent:
        clock.advance(step_sec)
        ev_out = engine.process_event(event)
        record = {"scenario": scenario, "scenario_type": label, **ev_out.to_dict()}
        all_events_log.append(record)
        if sleep_sec > 0.0:
            time.sleep(sleep_sec)
        return ev_out

    try:
        # Scenario 1: Normal sequential readings (recorded dev replay engine 1, cycles 1..40)
        clock = InjectableClock()
        engine = DiagnosticEngine(rul_predictor, scorer, range_validator, cfg, clock_fn=clock)
        s1_outs = [
            _run_step(
                engine,
                "1_normal_sequential",
                "recorded_development_replay",
                _row_to_event(r, clock.current),
                clock,
            )
            for r in unit1_rows[:40]
        ]
        scenario_summaries.append(
            {
                "scenario": "1_normal_sequential",
                "type": "recorded_development_replay",
                "events": len(s1_outs),
                "states_observed": sorted({o.current_state for o in s1_outs}),
                "final_state": s1_outs[-1].current_state,
                "mean_latency_ms": float(sum(o.total_processing_ms for o in s1_outs) / len(s1_outs)),
            }
        )

        # Scenario 2: Full-lifecycle degradation progression (recorded dev replay engine 5)
        clock = InjectableClock()
        engine = DiagnosticEngine(rul_predictor, scorer, range_validator, cfg, clock_fn=clock)
        s2_outs = [
            _run_step(
                engine,
                "2_persistent_lifecycle_progression",
                "recorded_development_replay",
                _row_to_event(r, clock.current),
                clock,
            )
            for r in unit5_rows
        ]
        transitions_s2 = [
            {"cycle": o.cycle, "from": o.previous_state, "to": o.current_state, "rul": o.rul_cycles, "is_anomaly": o.is_anomaly, "reasons": o.reason_codes}
            for o in s2_outs
            if o.previous_state != o.current_state
        ]
        scenario_summaries.append(
            {
                "scenario": "2_persistent_lifecycle_progression",
                "type": "recorded_development_replay",
                "engine_unit": 5,
                "events": len(s2_outs),
                "anomaly_flags": sum(1 for o in s2_outs if o.is_anomaly),
                "range_warnings_events": sum(1 for o in s2_outs if (o.range_warning_count or 0) > 0),
                "final_state": s2_outs[-1].current_state,
                "transitions": transitions_s2,
            }
        )

        # Scenario 3: Transient anomaly + hysteresis recovery (synthetic fault injection)
        clock = InjectableClock()
        engine = DiagnosticEngine(rul_predictor, scorer, range_validator, cfg, clock_fn=clock)
        s3_outs: list[DiagnosticEvent] = []
        for idx, r in enumerate(unit1_rows[:12]):
            row_copy = dict(r)
            if idx == 4:
                # Inject single-cycle out-of-distribution spike -> WATCH, not WARNING
                row_copy["sensor_4"] = 1480.0
                row_copy["sensor_11"] = 49.5
            s3_outs.append(
                _run_step(
                    engine,
                    "3_transient_anomaly_recovery",
                    "synthetic_fault_injection",
                    _row_to_event(row_copy, clock.current, asset_id="syn_transient_01"),
                    clock,
                )
            )
        scenario_summaries.append(
            {
                "scenario": "3_transient_anomaly_recovery",
                "type": "synthetic_fault_injection",
                "events": len(s3_outs),
                "state_sequence": [o.current_state for o in s3_outs],
                "final_state": s3_outs[-1].current_state,
            }
        )

        # Scenario 4: Invalid readings -> UNKNOWN -> valid recovery (synthetic fault injection)
        clock = InjectableClock()
        engine = DiagnosticEngine(rul_predictor, scorer, range_validator, cfg, clock_fn=clock)
        s4_outs: list[DiagnosticEvent] = []
        for idx, r in enumerate(unit1_rows[:8]):
            row_copy = dict(r)
            if idx == 3:
                row_copy["sensor_2"] = float("nan")
            s4_outs.append(
                _run_step(
                    engine,
                    "4_invalid_reading_unknown",
                    "synthetic_fault_injection",
                    _row_to_event(row_copy, clock.current, asset_id="syn_invalid_01"),
                    clock,
                )
            )
        scenario_summaries.append(
            {
                "scenario": "4_invalid_reading_unknown",
                "type": "synthetic_fault_injection",
                "events": len(s4_outs),
                "state_sequence": [o.current_state for o in s4_outs],
                "dispositions": [o.disposition for o in s4_outs],
            }
        )

        # Scenario 5: Duplicate, conflicting duplicate, out-of-order, non-monotonic, excessive gap
        clock = InjectableClock()
        engine = DiagnosticEngine(rul_predictor, scorer, range_validator, cfg, clock_fn=clock)
        base_r1 = dict(unit1_rows[0])
        base_r2 = dict(unit1_rows[1])
        base_r3 = dict(unit1_rows[2])
        base_r15 = dict(unit1_rows[14])  # cycle 15 -> gap > max_cycle_gap=5
        s5_events = [
            _row_to_event(base_r1, clock.advance(1.0), asset_id="syn_order_01"),
            _row_to_event(base_r2, clock.advance(1.0), asset_id="syn_order_01"),
            # Exact duplicate of cycle 2 (same timestamp)
            _row_to_event(base_r2, clock.current, asset_id="syn_order_01"),
            # Conflicting duplicate of cycle 2 (modified sensor_4)
            _row_to_event({**base_r2, "sensor_4": 1450.0}, clock.current, asset_id="syn_order_01"),
            # Out-of-order cycle 1 after cycle 2
            _row_to_event(base_r1, clock.advance(1.0), asset_id="syn_order_01"),
            # Non-monotonic timestamp on cycle 3
            _row_to_event(base_r3, clock.current - 5.0, asset_id="syn_order_01"),
            # Excessive cycle gap jump to cycle 15
            _row_to_event(base_r15, clock.advance(1.0), asset_id="syn_order_01"),
        ]
        s5_outs = []
        for ev in s5_events:
            out = engine.process_event(ev)
            all_events_log.append({"scenario": "5_duplicate_and_ordering", "scenario_type": "synthetic_fault_injection", **out.to_dict()})
            s5_outs.append(out)
        scenario_summaries.append(
            {
                "scenario": "5_duplicate_and_ordering",
                "type": "synthetic_fault_injection",
                "dispositions": [o.disposition for o in s5_outs],
                "states": [o.current_state for o in s5_outs],
            }
        )

        # Scenario 6: Interleaved independent engine streams (dev engine 1 early vs engine 11 late)
        clock = InjectableClock()
        engine = DiagnosticEngine(rul_predictor, scorer, range_validator, cfg, clock_fn=clock)
        s6_outs: list[DiagnosticEvent] = []
        tail_11 = unit11_rows[-10:]
        for i in range(10):
            s6_outs.append(
                _run_step(
                    engine,
                    "6_interleaved_engines",
                    "recorded_development_replay",
                    _row_to_event(unit1_rows[i], clock.current),
                    clock,
                )
            )
            s6_outs.append(
                _run_step(
                    engine,
                    "6_interleaved_engines",
                    "recorded_development_replay",
                    _row_to_event(tail_11[i], clock.current),
                    clock,
                )
            )
        scenario_summaries.append(
            {
                "scenario": "6_interleaved_engines",
                "type": "recorded_development_replay",
                "engine_1_final_state": engine.get_state(("dev_fleet", "fd001_engine_001", "FD001_DEV_REPLAY")),
                "engine_11_final_state": engine.get_state(("dev_fleet", "fd001_engine_011", "FD001_DEV_REPLAY")),
            }
        )

        # Scenario 7: Recovery from persistent WARNING -> WATCH -> NORMAL (synthetic fault injection)
        clock = InjectableClock()
        engine = DiagnosticEngine(rul_predictor, scorer, range_validator, cfg, clock_fn=clock)
        s7_outs: list[DiagnosticEvent] = []
        for step_idx in range(12):
            r = dict(unit1_rows[step_idx])
            if step_idx < 3:
                # Persistent 3-cycle multi-sensor degradation spike -> WATCH -> WARNING
                r["sensor_4"] = 1480.0
                r["sensor_11"] = 49.5
                r["sensor_15"] = 8.70
            s7_outs.append(
                _run_step(
                    engine,
                    "7_persistent_recovery",
                    "synthetic_fault_injection",
                    _row_to_event(r, clock.current, asset_id="syn_recovery_01"),
                    clock,
                )
            )
        scenario_summaries.append(
            {
                "scenario": "7_persistent_recovery",
                "type": "synthetic_fault_injection",
                "state_sequence": [o.current_state for o in s7_outs],
                "final_state": s7_outs[-1].current_state,
            }
        )

        # Scenario 8: Inference failure / direct .venv-v2 anomaly incompatibility -> UNKNOWN
        clock = InjectableClock()
        incompatible_scorer = DirectAnomalyScorer()  # Fails in .venv-v2 sklearn 1.10.0
        engine_fail = DiagnosticEngine(rul_predictor, incompatible_scorer, range_validator, cfg, clock_fn=clock)
        s8_out = _run_step(
            engine_fail,
            "8_inference_failure_degraded",
            "synthetic_and_env_failure",
            _row_to_event(unit1_rows[0], clock.current, asset_id="syn_fail_01"),
            clock,
        )
        scenario_summaries.append(
            {
                "scenario": "8_inference_failure_degraded",
                "type": "synthetic_and_env_failure",
                "anomaly_scorer_available": incompatible_scorer.available,
                "anomaly_error_code": incompatible_scorer.load_error_code,
                "state": s8_out.current_state,
                "reason_codes": s8_out.reason_codes,
                "degraded_flags": s8_out.degraded_flags,
            }
        )
    finally:
        if hasattr(scorer, "close"):
            scorer.close()

    # Persist structured logs and summary
    jsonl_path = reports_dir / "diagnostic_events_sample.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as handle:
        for rec in all_events_log:
            handle.write(json.dumps(rec) + "\n")

    summary_payload = {
        "disclaimer": (
            "Development replay uses only the 10 mutually non-reserved FD001 validation "
            "engines plus clearly labeled synthetic fault-injection scenarios. Replay timestamps "
            "are synthetic (`synthetic_replay_clock`), not recorded live vehicle timestamps. "
            "No ground-truth anomaly labels exist; no confirmed fault-detection accuracy or "
            "lead-time claims are made."
        ),
        "development_replay_units": DEVELOPMENT_REPLAY_UNITS,
        "total_events_logged": len(all_events_log),
        "scenarios": scenario_summaries,
    }
    (reports_dir / "replay_scenarios_summary.json").write_text(
        json.dumps(summary_payload, indent=2),
        encoding="utf-8",
    )
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="SentinelX Stage 3 FD001 Replay CLI")
    parser.add_argument("--rate-hz", type=float, default=0.0, help="Playback rate in Hz (0 = fast-forward)")
    parser.add_argument("--no-bridge", action="store_true", help="Disable .venv anomaly bridge")
    args = parser.parse_args()

    result = run_replay_demonstration(
        rate_hz=args.rate_hz,
        use_anomaly_bridge=not args.no_bridge,
    )
    print("=== Stage 3 Telemetry Replay Summary ===")
    print(json.dumps(result["scenarios"], indent=2))


if __name__ == "__main__":
    main()
