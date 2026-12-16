"""Stateful deterministic hybrid diagnostic finite-state machine."""

from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from src.v2.anomaly_adapter import (
    AnomalyScoreResult,
    AnomalyScorer,
    RangeValidationResult,
    SensorRangeValidator,
)
from src.v2.config import REPO_ROOT
from src.v2.edge_runtime import EdgeOnnxRulPredictor
from src.v2.telemetry import EngineKey, SequentialTelemetryBuffer, TelemetryEvent


DEFAULT_DIAGNOSTIC_CONFIG_PATH = REPO_ROOT / "models" / "v2" / "stage3" / "diagnostic_config.json"

SEVERITY_RANK = {
    "NORMAL": 0,
    "WATCH": 1,
    "WARNING": 2,
    "CRITICAL": 3,
}
RANK_TO_STATE = {rank: state for state, rank in SEVERITY_RANK.items()}
VALID_STATES = ("NORMAL", "WATCH", "WARNING", "CRITICAL", "UNKNOWN")


@dataclass(frozen=True)
class DiagnosticConfig:
    """Configurable experimental thresholds, persistence, and hysteresis rules."""

    rul_watch_cycles: float = 75.0
    rul_warning_cycles: float = 45.0
    rul_critical_cycles: float = 20.0
    rul_contradiction_high_cycles: float = 100.0
    rul_low_anomaly_combo_cycles: float = 30.0
    rul_hysteresis_margin: float = 5.0

    watch_persistence: int = 2
    warning_persistence: int = 2
    anomaly_warning_persistence: int = 3
    critical_persistence: int = 2
    critical_combo_persistence: int = 3

    range_watch_min_warnings: int = 1
    range_warning_min_warnings: int = 2
    range_severe_min_warnings: int = 5

    recovery_hysteresis_cycles: int = 3
    unknown_recovery_cycles: int = 2
    require_all_models: bool = True

    max_engines: int = 64
    max_window_cycles: int = 30
    max_staleness_sec: float = 30.0
    max_future_skew_sec: float = 5.0
    max_cycle_gap: int = 5

    @classmethod
    def from_json(cls, path: Path = DEFAULT_DIAGNOSTIC_CONFIG_PATH) -> "DiagnosticConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        buf = raw.get("buffer", {})
        return cls(
            rul_watch_cycles=float(raw["rul_watch_cycles"]),
            rul_warning_cycles=float(raw["rul_warning_cycles"]),
            rul_critical_cycles=float(raw["rul_critical_cycles"]),
            rul_contradiction_high_cycles=float(raw["rul_contradiction_high_cycles"]),
            rul_low_anomaly_combo_cycles=float(raw["rul_low_anomaly_combo_cycles"]),
            rul_hysteresis_margin=float(raw["rul_hysteresis_margin"]),
            watch_persistence=int(raw["watch_persistence"]),
            warning_persistence=int(raw["warning_persistence"]),
            anomaly_warning_persistence=int(raw["anomaly_warning_persistence"]),
            critical_persistence=int(raw["critical_persistence"]),
            critical_combo_persistence=int(raw["critical_combo_persistence"]),
            range_watch_min_warnings=int(raw["range_watch_min_warnings"]),
            range_warning_min_warnings=int(raw["range_warning_min_warnings"]),
            range_severe_min_warnings=int(raw["range_severe_min_warnings"]),
            recovery_hysteresis_cycles=int(raw["recovery_hysteresis_cycles"]),
            unknown_recovery_cycles=int(raw["unknown_recovery_cycles"]),
            require_all_models=bool(raw["require_all_models"]),
            max_engines=int(buf.get("max_engines", 64)),
            max_window_cycles=int(buf.get("max_window_cycles", 30)),
            max_staleness_sec=float(buf.get("max_staleness_sec", 30.0)),
            max_future_skew_sec=float(buf.get("max_future_skew_sec", 5.0)),
            max_cycle_gap=int(buf.get("max_cycle_gap", 5)),
        )


@dataclass
class _EngineDiagnosticState:
    initialized: bool = False
    current_state: str = "UNKNOWN"
    unknown_lock: bool = False
    rul_watch_streak: int = 0
    rul_warning_streak: int = 0
    rul_critical_streak: int = 0
    anomaly_streak: int = 0
    range_warning_streak: int = 0
    range_severe_streak: int = 0
    critical_combo_streak: int = 0
    recovery_clean_streak: int = 0
    unknown_recovery_streak: int = 0
    rul_history: deque[float] = field(default_factory=lambda: deque(maxlen=30))

    def reset_persistence_streaks(self) -> None:
        self.rul_watch_streak = 0
        self.rul_warning_streak = 0
        self.rul_critical_streak = 0
        self.anomaly_streak = 0
        self.range_warning_streak = 0
        self.range_severe_streak = 0
        self.critical_combo_streak = 0
        self.recovery_clean_streak = 0

    def snapshot_counters(self) -> dict[str, int]:
        return {
            "rul_watch_streak": self.rul_watch_streak,
            "rul_warning_streak": self.rul_warning_streak,
            "rul_critical_streak": self.rul_critical_streak,
            "anomaly_streak": self.anomaly_streak,
            "range_warning_streak": self.range_warning_streak,
            "range_severe_streak": self.range_severe_streak,
            "critical_combo_streak": self.critical_combo_streak,
            "recovery_clean_streak": self.recovery_clean_streak,
            "unknown_recovery_streak": self.unknown_recovery_streak,
        }


@dataclass(frozen=True)
class DiagnosticEvent:
    """Structured deterministic output emitted per processed telemetry event."""

    fleet_id: str
    asset_id: str
    dataset_id: str
    cycle: int | None
    timestamp: float | None
    timestamp_source: str
    disposition: str
    previous_state: str
    current_state: str
    reason_codes: list[str]
    persistence_counters: dict[str, int]
    rul_cycles: float | None
    rul_mean_window: float | None
    anomaly_available: bool
    anomaly_score: float | None
    anomaly_threshold: float | None
    is_anomaly: bool | None
    range_warning_count: int | None
    range_warning_features: list[str]
    degraded_flags: list[str]
    evicted_engines: list[list[str]]
    total_processing_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DiagnosticEngine:
    """Deterministic finite-state machine coordinating telemetry, RUL, anomaly, and range checks."""

    def __init__(
        self,
        rul_predictor: EdgeOnnxRulPredictor | Any,
        anomaly_scorer: AnomalyScorer,
        range_validator: SensorRangeValidator,
        config: DiagnosticConfig = DiagnosticConfig(),
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.rul_predictor = rul_predictor
        self.anomaly_scorer = anomaly_scorer
        self.range_validator = range_validator
        self.config = config
        self.buffer = SequentialTelemetryBuffer(
            max_engines=config.max_engines,
            max_window_cycles=config.max_window_cycles,
            max_staleness_sec=config.max_staleness_sec,
            max_future_skew_sec=config.max_future_skew_sec,
            max_cycle_gap=config.max_cycle_gap,
            clock_fn=clock_fn,
        )
        self._states: dict[EngineKey, _EngineDiagnosticState] = {}

    def active_engines(self) -> list[EngineKey]:
        return list(self._states.keys())

    def get_state(self, engine_key: EngineKey) -> str:
        st = self._states.get(engine_key)
        return st.current_state if st is not None else "UNKNOWN"

    def get_counters(self, engine_key: EngineKey) -> dict[str, int]:
        st = self._states.get(engine_key)
        return st.snapshot_counters() if st is not None else {}

    def get_rul_history(self, engine_key: EngineKey) -> list[float]:
        st = self._states.get(engine_key)
        return list(st.rul_history) if st is not None else []

    def reset_engine(self, engine_key: EngineKey) -> None:
        """Atomically clear telemetry buffer, RUL history, persistence counters, and FSM state."""
        self.buffer.reset_engine(engine_key)
        self._states.pop(engine_key, None)

    def reset_all(self) -> None:
        """Atomically clear state across all engines."""
        self.buffer.reset_all()
        self._states.clear()

    def _get_or_create_state(self, key: EngineKey) -> _EngineDiagnosticState:
        st = self._states.get(key)
        if st is None:
            st = _EngineDiagnosticState(
                rul_history=deque(maxlen=self.config.max_window_cycles)
            )
            self._states[key] = st
        return st

    def _evict_from_state_map(self, evicted: list[EngineKey]) -> None:
        for ev_key in evicted:
            self._states.pop(ev_key, None)

    def process_event(self, event: TelemetryEvent) -> DiagnosticEvent:
        """Process one telemetry event deterministically and emit a DiagnosticEvent."""
        t0 = time.perf_counter_ns()
        key = event.engine_key
        ingest = self.buffer.ingest(event)

        # Keep FSM state & prediction history strictly synchronized with buffer LRU eviction.
        if ingest.evicted_engines:
            self._evict_from_state_map(ingest.evicted_engines)

        st = self._states.get(key)
        prev_state = st.current_state if st is not None else "UNKNOWN"

        # 1. Rejected ordering/duplicate/future-timestamp events: do NOT mutate state or counters.
        if ingest.disposition in {
            "IGNORED_DUPLICATE",
            "REJECTED_CONFLICTING_DUPLICATE",
            "REJECTED_OUT_OF_ORDER",
            "REJECTED_NON_MONOTONIC_TIMESTAMP",
            "REJECTED_FUTURE_TIMESTAMP",
        }:
            return DiagnosticEvent(
                fleet_id=event.fleet_id,
                asset_id=event.asset_id,
                dataset_id=event.dataset_id,
                cycle=ingest.cycle,
                timestamp=ingest.timestamp,
                timestamp_source=event.timestamp_source,
                disposition=ingest.disposition,
                previous_state=prev_state,
                current_state=prev_state,
                reason_codes=[ingest.disposition],
                persistence_counters=st.snapshot_counters() if st else {},
                rul_cycles=None,
                rul_mean_window=(
                    float(sum(st.rul_history) / len(st.rul_history))
                    if (st and st.rul_history)
                    else None
                ),
                anomaly_available=False,
                anomaly_score=None,
                anomaly_threshold=None,
                is_anomaly=None,
                range_warning_count=None,
                range_warning_features=[],
                degraded_flags=[],
                evicted_engines=[list(k) for k in ingest.evicted_engines],
                total_processing_ms=(time.perf_counter_ns() - t0) / 1e6,
            )

        # 2. Invalid or stale telemetry -> transition to UNKNOWN without advancing alert streaks.
        if ingest.disposition in {"REJECTED_INVALID_TELEMETRY", "REJECTED_STALE_TELEMETRY"}:
            st = self._get_or_create_state(key)
            reason = (
                "INVALID_TELEMETRY"
                if ingest.disposition == "REJECTED_INVALID_TELEMETRY"
                else "STALE_TELEMETRY"
            )
            st.initialized = True
            st.unknown_lock = True
            st.current_state = "UNKNOWN"
            st.recovery_clean_streak = 0
            st.unknown_recovery_streak = 0
            return DiagnosticEvent(
                fleet_id=event.fleet_id,
                asset_id=event.asset_id,
                dataset_id=event.dataset_id,
                cycle=ingest.cycle,
                timestamp=ingest.timestamp,
                timestamp_source=event.timestamp_source,
                disposition=ingest.disposition,
                previous_state=prev_state,
                current_state="UNKNOWN",
                reason_codes=[reason],
                persistence_counters=st.snapshot_counters(),
                rul_cycles=None,
                rul_mean_window=(
                    float(sum(st.rul_history) / len(st.rul_history))
                    if st.rul_history
                    else None
                ),
                anomaly_available=False,
                anomaly_score=None,
                anomaly_threshold=None,
                is_anomaly=None,
                range_warning_count=None,
                range_warning_features=[],
                degraded_flags=[reason],
                evicted_engines=[list(k) for k in ingest.evicted_engines],
                total_processing_ms=(time.perf_counter_ns() - t0) / 1e6,
            )

        # Event was accepted by buffer.
        st = self._get_or_create_state(key)
        reason_codes: list[str] = []
        degraded_flags: list[str] = []

        if ingest.excessive_cycle_gap:
            st.reset_persistence_streaks()
            st.rul_history.clear()
            reason_codes.append("EXCESSIVE_CYCLE_GAP_RESET")

        flat_reading = event.to_flat_reading()

        # 3. Run RUL inference, anomaly scoring, and observed-range validation.
        rul_cycles: float | None = None
        rul_ok = False
        try:
            rul_res = self.rul_predictor.predict_one(flat_reading)
            rul_cycles = float(rul_res.predicted_rul_cycles)
            rul_ok = True
        except Exception as exc:
            degraded_flags.append(f"RUL_INFERENCE_FAILED:{type(exc).__name__}")
            reason_codes.append("RUL_INFERENCE_FAILED")

        anomaly_res: AnomalyScoreResult = self.anomaly_scorer.score_one(flat_reading)
        if not anomaly_res.available:
            err_code = anomaly_res.error_code or "ANOMALY_MODEL_UNAVAILABLE"
            degraded_flags.append(err_code)
            reason_codes.append(err_code)

        range_res: RangeValidationResult = self.range_validator.inspect(flat_reading)
        range_warn_features = [w["feature"] for w in range_res.warnings]

        # 4. Missing or failed required model evidence -> UNKNOWN (never silently NORMAL).
        missing_required_anomaly = self.config.require_all_models and not anomaly_res.available
        if not rul_ok or missing_required_anomaly:
            st.initialized = True
            st.unknown_lock = True
            st.current_state = "UNKNOWN"
            st.recovery_clean_streak = 0
            st.unknown_recovery_streak = 0
            return DiagnosticEvent(
                fleet_id=event.fleet_id,
                asset_id=event.asset_id,
                dataset_id=event.dataset_id,
                cycle=ingest.cycle,
                timestamp=ingest.timestamp,
                timestamp_source=event.timestamp_source,
                disposition=ingest.disposition,
                previous_state=prev_state,
                current_state="UNKNOWN",
                reason_codes=reason_codes,
                persistence_counters=st.snapshot_counters(),
                rul_cycles=rul_cycles,
                rul_mean_window=(
                    float(sum(st.rul_history) / len(st.rul_history))
                    if st.rul_history
                    else None
                ),
                anomaly_available=anomaly_res.available,
                anomaly_score=anomaly_res.score,
                anomaly_threshold=anomaly_res.threshold,
                is_anomaly=anomaly_res.is_anomaly,
                range_warning_count=range_res.warning_count,
                range_warning_features=range_warn_features,
                degraded_flags=degraded_flags,
                evicted_engines=[list(k) for k in ingest.evicted_engines],
                total_processing_ms=(time.perf_counter_ns() - t0) / 1e6,
            )

        assert rul_cycles is not None
        st.rul_history.append(rul_cycles)
        rul_mean_win = float(sum(st.rul_history) / len(st.rul_history))
        is_anom = bool(anomaly_res.is_anomaly) if anomaly_res.available else False
        warn_cnt = range_res.warning_count

        # 5. UNKNOWN recovery gate (only when previously locked in UNKNOWN).
        if st.unknown_lock:
            st.unknown_recovery_streak += 1
            if st.unknown_recovery_streak < self.config.unknown_recovery_cycles:
                st.current_state = "UNKNOWN"
                reason_codes.append("RECOVERING_FROM_UNKNOWN")
                return DiagnosticEvent(
                    fleet_id=event.fleet_id,
                    asset_id=event.asset_id,
                    dataset_id=event.dataset_id,
                    cycle=ingest.cycle,
                    timestamp=ingest.timestamp,
                    timestamp_source=event.timestamp_source,
                    disposition=ingest.disposition,
                    previous_state=prev_state,
                    current_state="UNKNOWN",
                    reason_codes=reason_codes,
                    persistence_counters=st.snapshot_counters(),
                    rul_cycles=rul_cycles,
                    rul_mean_window=rul_mean_win,
                    anomaly_available=anomaly_res.available,
                    anomaly_score=anomaly_res.score,
                    anomaly_threshold=anomaly_res.threshold,
                    is_anomaly=anomaly_res.is_anomaly,
                    range_warning_count=warn_cnt,
                    range_warning_features=range_warn_features,
                    degraded_flags=degraded_flags,
                    evicted_engines=[list(k) for k in ingest.evicted_engines],
                    total_processing_ms=(time.perf_counter_ns() - t0) / 1e6,
                )
            st.unknown_lock = False
            st.unknown_recovery_streak = 0
            reason_codes.append("RECOVERED_FROM_UNKNOWN")

        # 6. Update consecutive persistence counters.
        st.rul_critical_streak = (
            st.rul_critical_streak + 1
            if rul_cycles <= self.config.rul_critical_cycles
            else 0
        )
        st.rul_warning_streak = (
            st.rul_warning_streak + 1
            if rul_cycles <= self.config.rul_warning_cycles
            else 0
        )
        st.rul_watch_streak = (
            st.rul_watch_streak + 1
            if rul_cycles <= self.config.rul_watch_cycles
            else 0
        )
        st.anomaly_streak = st.anomaly_streak + 1 if is_anom else 0
        st.range_warning_streak = (
            st.range_warning_streak + 1
            if warn_cnt >= self.config.range_warning_min_warnings
            else 0
        )
        st.range_severe_streak = (
            st.range_severe_streak + 1
            if warn_cnt >= self.config.range_severe_min_warnings
            else 0
        )
        st.critical_combo_streak = (
            st.critical_combo_streak + 1
            if (rul_cycles <= self.config.rul_low_anomaly_combo_cycles and is_anom)
            else 0
        )

        # 7. Evaluate candidate severity (highest matching severity wins).
        crit_reasons: list[str] = []
        if st.rul_critical_streak >= self.config.critical_persistence:
            crit_reasons.append("PERSISTENT_CRITICAL_RUL")
        if st.critical_combo_streak >= self.config.critical_combo_persistence:
            crit_reasons.append("PERSISTENT_LOW_RUL_AND_ANOMALY")
        if st.range_severe_streak >= self.config.critical_persistence and (
            is_anom or rul_cycles <= self.config.rul_warning_cycles
        ):
            crit_reasons.append("SEVERE_RANGE_BREACH_WITH_DEGRADATION")

        warn_reasons: list[str] = []
        if st.rul_warning_streak >= self.config.warning_persistence:
            warn_reasons.append("PERSISTENT_WARNING_RUL")
        if st.anomaly_streak >= self.config.anomaly_warning_persistence:
            warn_reasons.append("PERSISTENT_ANOMALY_FLAGS")
        if st.range_warning_streak >= self.config.warning_persistence:
            warn_reasons.append("PERSISTENT_RANGE_WARNINGS")

        watch_reasons: list[str] = []
        if st.rul_watch_streak >= self.config.watch_persistence:
            watch_reasons.append("PERSISTENT_WATCH_RUL")
        if is_anom and st.anomaly_streak < self.config.anomaly_warning_persistence:
            watch_reasons.append("TRANSIENT_ANOMALY_FLAG")
        if warn_cnt >= self.config.range_watch_min_warnings and (
            st.range_warning_streak < self.config.warning_persistence
        ):
            watch_reasons.append("SENSOR_RANGE_WARNING")

        # Contradictory model output annotations (handled explicitly, never hidden).
        if rul_cycles > self.config.rul_contradiction_high_cycles and (
            st.anomaly_streak >= self.config.anomaly_warning_persistence
            or st.range_warning_streak >= self.config.warning_persistence
        ):
            warn_reasons.append("CONTRADICTORY_HIGH_RUL_PERSISTENT_ANOMALY")
        if rul_cycles <= self.config.rul_low_anomaly_combo_cycles and not is_anom:
            reason_codes.append("LOW_RUL_WITHOUT_ANOMALY_FLAG")

        if crit_reasons:
            candidate_state = "CRITICAL"
            reason_codes.extend(crit_reasons)
        elif warn_reasons:
            candidate_state = "WARNING"
            reason_codes.extend(warn_reasons)
        elif watch_reasons:
            candidate_state = "WATCH"
            reason_codes.extend(watch_reasons)
        else:
            candidate_state = "NORMAL"

        # 8. Escalation, persistence hold, and hysteresis demotion.
        if not st.initialized or st.current_state == "UNKNOWN":
            st.initialized = True
            next_state = candidate_state
            st.recovery_clean_streak = 0
            if next_state == "NORMAL" and "RECOVERED_FROM_UNKNOWN" not in reason_codes:
                reason_codes.append("INITIAL_NORMAL")
        else:
            curr_rank = SEVERITY_RANK.get(st.current_state, 0)
            cand_rank = SEVERITY_RANK[candidate_state]

            if cand_rank > curr_rank:
                next_state = candidate_state
                st.recovery_clean_streak = 0
            elif cand_rank == curr_rank:
                next_state = st.current_state
                st.recovery_clean_streak = 0
                if next_state == "NORMAL":
                    reason_codes.append("HEALTHY_WITHIN_THRESHOLDS")
            else:
                # Candidate is lower severity than current_state: apply hysteresis gate.
                margin = self.config.rul_hysteresis_margin
                if st.current_state == "CRITICAL":
                    hysteresis_clear = (
                        rul_cycles > self.config.rul_critical_cycles + margin
                        and not (is_anom and rul_cycles <= self.config.rul_low_anomaly_combo_cycles + margin)
                        and warn_cnt < self.config.range_severe_min_warnings
                    )
                elif st.current_state == "WARNING":
                    hysteresis_clear = (
                        rul_cycles > self.config.rul_warning_cycles + margin
                        and not is_anom
                        and warn_cnt < self.config.range_warning_min_warnings
                    )
                else:  # WATCH
                    hysteresis_clear = (
                        rul_cycles > self.config.rul_watch_cycles + margin
                        and not is_anom
                        and warn_cnt == 0
                    )

                if hysteresis_clear:
                    st.recovery_clean_streak += 1
                    if st.recovery_clean_streak >= self.config.recovery_hysteresis_cycles:
                        next_state = RANK_TO_STATE[curr_rank - 1]
                        st.recovery_clean_streak = 0
                        reason_codes.append(f"HYSTERESIS_STEP_DOWN_TO_{next_state}")
                    else:
                        next_state = st.current_state
                        reason_codes.append("HYSTERESIS_HOLD")
                else:
                    st.recovery_clean_streak = 0
                    next_state = st.current_state
                    reason_codes.append("HYSTERESIS_MARGIN_NOT_MET")

        st.current_state = next_state
        return DiagnosticEvent(
            fleet_id=event.fleet_id,
            asset_id=event.asset_id,
            dataset_id=event.dataset_id,
            cycle=ingest.cycle,
            timestamp=ingest.timestamp,
            timestamp_source=event.timestamp_source,
            disposition=ingest.disposition,
            previous_state=prev_state,
            current_state=next_state,
            reason_codes=reason_codes,
            persistence_counters=st.snapshot_counters(),
            rul_cycles=rul_cycles,
            rul_mean_window=rul_mean_win,
            anomaly_available=anomaly_res.available,
            anomaly_score=anomaly_res.score,
            anomaly_threshold=anomaly_res.threshold,
            is_anomaly=anomaly_res.is_anomaly,
            range_warning_count=warn_cnt,
            range_warning_features=range_warn_features,
            degraded_flags=degraded_flags,
            evicted_engines=[list(k) for k in ingest.evicted_engines],
            total_processing_ms=(time.perf_counter_ns() - t0) / 1e6,
        )
