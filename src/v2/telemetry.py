"""Sequential telemetry event schema and bounded per-engine causal buffer."""

from __future__ import annotations

import math
import time
from collections import OrderedDict, deque
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping

import numpy as np


SETTING_KEYS = tuple(f"setting_{i}" for i in range(1, 4))
SENSOR_KEYS = tuple(f"sensor_{i}" for i in range(1, 22))
DEFAULT_MONITORED_SENSORS = ("sensor_4", "sensor_11", "sensor_12", "sensor_15", "sensor_20")

EngineKey = tuple[str, str, str]


@dataclass(frozen=True)
class TelemetryEvent:
    """Structured sequential engine telemetry event."""

    fleet_id: str
    asset_id: str
    dataset_id: str
    cycle: int
    timestamp: float
    settings: dict[str, float]
    sensors: dict[str, float]
    timestamp_source: str = "recorded"

    @property
    def engine_key(self) -> EngineKey:
        return (self.fleet_id, self.asset_id, self.dataset_id)

    def to_flat_reading(self) -> dict[str, Any]:
        reading: dict[str, Any] = {"cycle": int(self.cycle)}
        reading.update(self.settings)
        reading.update(self.sensors)
        return reading

    def validate(self) -> list[str]:
        """Return validation error descriptions; empty list if valid."""
        errors: list[str] = []
        if not self.fleet_id or not isinstance(self.fleet_id, str):
            errors.append("fleet_id must be a non-empty string")
        if not self.asset_id or not isinstance(self.asset_id, str):
            errors.append("asset_id must be a non-empty string")
        if not self.dataset_id or not isinstance(self.dataset_id, str):
            errors.append("dataset_id must be a non-empty string")
        if isinstance(self.cycle, bool) or not isinstance(self.cycle, int) or self.cycle < 1:
            errors.append(f"cycle must be an integer >= 1, got {self.cycle!r}")
        if (
            isinstance(self.timestamp, bool)
            or not isinstance(self.timestamp, (int, float))
            or not math.isfinite(float(self.timestamp))
        ):
            errors.append(f"timestamp must be a finite number, got {self.timestamp!r}")

        for key in SETTING_KEYS:
            if key not in self.settings:
                errors.append(f"missing {key}")
            else:
                val = self.settings[key]
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    errors.append(f"non-finite or invalid {key}: {val!r}")

        for key in SENSOR_KEYS:
            if key not in self.sensors:
                errors.append(f"missing {key}")
            else:
                val = self.sensors[key]
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    errors.append(f"non-finite or invalid {key}: {val!r}")

        return errors


@dataclass
class _EngineBufferState:
    window: deque[dict[str, float]]
    last_cycle: int | None = None
    last_timestamp: float | None = None
    last_flat_values: dict[str, float] | None = None


@dataclass(frozen=True)
class BufferIngestionResult:
    """Result of ingesting a telemetry event into SequentialTelemetryBuffer."""

    accepted: bool
    disposition: str
    engine_key: EngineKey
    cycle: int | None
    timestamp: float | None
    window_length: int
    cycle_gap: int | None
    excessive_cycle_gap: bool
    stale_age_sec: float | None
    rolling_features: dict[str, float] = field(default_factory=dict)
    evicted_engines: list[EngineKey] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["engine_key"] = list(self.engine_key)
        payload["evicted_engines"] = [list(k) for k in self.evicted_engines]
        return payload


class SequentialTelemetryBuffer:
    """
    Bounded per-engine sequential telemetry buffer with causal rolling statistics.

    Retention & eviction policy:
    - Holds at most `max_engines` independent engines; adding a new engine beyond
      capacity evicts the least-recently-seen engine (LRU) and returns its key so
      downstream diagnostic state can be evicted atomically.
    - Holds at most `max_window_cycles` most recent accepted readings per engine.
    - Duplicate, conflicting-duplicate, out-of-order, non-monotonic timestamp,
      future-skewed, stale, and invalid events do NOT mutate rolling history.
    """

    def __init__(
        self,
        max_engines: int = 64,
        max_window_cycles: int = 30,
        max_staleness_sec: float = 30.0,
        max_future_skew_sec: float = 5.0,
        max_cycle_gap: int = 5,
        clock_fn: Callable[[], float] = time.time,
        monitored_sensors: tuple[str, ...] = DEFAULT_MONITORED_SENSORS,
    ) -> None:
        if max_engines < 1:
            raise ValueError("max_engines must be >= 1")
        if max_window_cycles < 1:
            raise ValueError("max_window_cycles must be >= 1")
        if max_staleness_sec <= 0.0:
            raise ValueError("max_staleness_sec must be > 0")
        if max_future_skew_sec < 0.0:
            raise ValueError("max_future_skew_sec must be >= 0")
        if max_cycle_gap < 1:
            raise ValueError("max_cycle_gap must be >= 1")

        self.max_engines = int(max_engines)
        self.max_window_cycles = int(max_window_cycles)
        self.max_staleness_sec = float(max_staleness_sec)
        self.max_future_skew_sec = float(max_future_skew_sec)
        self.max_cycle_gap = int(max_cycle_gap)
        self.clock_fn = clock_fn
        self.monitored_sensors = tuple(monitored_sensors)

        self._engines: OrderedDict[EngineKey, _EngineBufferState] = OrderedDict()

    @property
    def active_engine_count(self) -> int:
        return len(self._engines)

    def active_engines(self) -> list[EngineKey]:
        return list(self._engines.keys())

    def get_window(self, engine_key: EngineKey) -> list[dict[str, float]]:
        state = self._engines.get(engine_key)
        if state is None:
            return []
        return [dict(item) for item in state.window]

    def reset_engine(self, engine_key: EngineKey) -> bool:
        """Clear all buffered telemetry for one engine."""
        return self._engines.pop(engine_key, None) is not None

    def reset_all(self) -> None:
        """Clear all buffered telemetry for all engines."""
        self._engines.clear()

    def _compute_causal_rolling_features(
        self, window: deque[dict[str, float]]
    ) -> dict[str, float]:
        if not window:
            return {}
        feats: dict[str, float] = {"window_count": float(len(window))}
        for sensor in self.monitored_sensors:
            vals = np.array([row[sensor] for row in window], dtype=np.float64)
            feats[f"{sensor}_rollmean"] = float(np.mean(vals))
            feats[f"{sensor}_rollstd"] = float(np.std(vals, ddof=0))
        return feats

    def ingest(self, event: TelemetryEvent) -> BufferIngestionResult:
        """Validate and conditionally append a telemetry event into causal buffer."""
        key = event.engine_key
        now_ts = float(self.clock_fn())

        # 1. Schema and finite-value validation
        val_errors = event.validate()
        if val_errors:
            existing = self._engines.get(key)
            return BufferIngestionResult(
                accepted=False,
                disposition="REJECTED_INVALID_TELEMETRY",
                engine_key=key,
                cycle=event.cycle if isinstance(event.cycle, int) else None,
                timestamp=float(event.timestamp) if isinstance(event.timestamp, (int, float)) and math.isfinite(float(event.timestamp)) else None,
                window_length=len(existing.window) if existing else 0,
                cycle_gap=None,
                excessive_cycle_gap=False,
                stale_age_sec=None,
                rolling_features=self._compute_causal_rolling_features(existing.window) if existing else {},
                errors=val_errors,
            )

        ev_ts = float(event.timestamp)
        ev_cycle = int(event.cycle)
        existing = self._engines.get(key)

        # 2. Future timestamp check
        if ev_ts - now_ts > self.max_future_skew_sec:
            return BufferIngestionResult(
                accepted=False,
                disposition="REJECTED_FUTURE_TIMESTAMP",
                engine_key=key,
                cycle=ev_cycle,
                timestamp=ev_ts,
                window_length=len(existing.window) if existing else 0,
                cycle_gap=None,
                excessive_cycle_gap=False,
                stale_age_sec=now_ts - ev_ts,
                rolling_features=self._compute_causal_rolling_features(existing.window) if existing else {},
                errors=[
                    f"Event timestamp {ev_ts:.3f} exceeds clock {now_ts:.3f} by {ev_ts - now_ts:.3f}s (> {self.max_future_skew_sec:.3f}s)."
                ],
            )

        # 3. Staleness check
        age_sec = now_ts - ev_ts
        if age_sec > self.max_staleness_sec:
            return BufferIngestionResult(
                accepted=False,
                disposition="REJECTED_STALE_TELEMETRY",
                engine_key=key,
                cycle=ev_cycle,
                timestamp=ev_ts,
                window_length=len(existing.window) if existing else 0,
                cycle_gap=None,
                excessive_cycle_gap=False,
                stale_age_sec=age_sec,
                rolling_features=self._compute_causal_rolling_features(existing.window) if existing else {},
                errors=[
                    f"Event age {age_sec:.3f}s exceeds max_staleness_sec {self.max_staleness_sec:.3f}s."
                ],
            )

        flat_vals = {
            k: float(v)
            for k, v in {**event.settings, **event.sensors}.items()
        }
        flat_vals["cycle"] = float(ev_cycle)

        # 4. Ordering & duplicate checks against existing engine state
        cycle_gap: int | None = None
        excessive_gap = False
        if existing is not None and existing.last_cycle is not None:
            if ev_cycle == existing.last_cycle:
                same_ts = existing.last_timestamp is not None and math.isclose(
                    ev_ts, existing.last_timestamp, rel_tol=0.0, abs_tol=1e-9
                )
                same_vals = (
                    existing.last_flat_values is not None
                    and all(
                        math.isclose(flat_vals[k], existing.last_flat_values[k], rel_tol=0.0, abs_tol=1e-9)
                        for k in flat_vals
                    )
                )
                disposition = (
                    "IGNORED_DUPLICATE"
                    if (same_ts and same_vals)
                    else "REJECTED_CONFLICTING_DUPLICATE"
                )
                self._engines.move_to_end(key)
                return BufferIngestionResult(
                    accepted=False,
                    disposition=disposition,
                    engine_key=key,
                    cycle=ev_cycle,
                    timestamp=ev_ts,
                    window_length=len(existing.window),
                    cycle_gap=0,
                    excessive_cycle_gap=False,
                    stale_age_sec=age_sec,
                    rolling_features=self._compute_causal_rolling_features(existing.window),
                    errors=[
                        f"Duplicate cycle {ev_cycle} ({disposition})."
                    ],
                )

            if ev_cycle < existing.last_cycle:
                self._engines.move_to_end(key)
                return BufferIngestionResult(
                    accepted=False,
                    disposition="REJECTED_OUT_OF_ORDER",
                    engine_key=key,
                    cycle=ev_cycle,
                    timestamp=ev_ts,
                    window_length=len(existing.window),
                    cycle_gap=ev_cycle - existing.last_cycle,
                    excessive_cycle_gap=False,
                    stale_age_sec=age_sec,
                    rolling_features=self._compute_causal_rolling_features(existing.window),
                    errors=[
                        f"Out-of-order cycle {ev_cycle} < last accepted cycle {existing.last_cycle}."
                    ],
                )

            if existing.last_timestamp is not None and ev_ts < existing.last_timestamp:
                self._engines.move_to_end(key)
                return BufferIngestionResult(
                    accepted=False,
                    disposition="REJECTED_NON_MONOTONIC_TIMESTAMP",
                    engine_key=key,
                    cycle=ev_cycle,
                    timestamp=ev_ts,
                    window_length=len(existing.window),
                    cycle_gap=ev_cycle - existing.last_cycle,
                    excessive_cycle_gap=False,
                    stale_age_sec=age_sec,
                    rolling_features=self._compute_causal_rolling_features(existing.window),
                    errors=[
                        f"Non-monotonic timestamp {ev_ts:.3f} < last timestamp {existing.last_timestamp:.3f}."
                    ],
                )

            cycle_gap = ev_cycle - existing.last_cycle
            if cycle_gap > self.max_cycle_gap:
                excessive_gap = True

        # 5. Allocate / LRU-evict if needed, and append accepted observation
        evicted: list[EngineKey] = []
        if existing is None:
            while len(self._engines) >= self.max_engines:
                evicted_key, _ = self._engines.popitem(last=False)
                evicted.append(evicted_key)
            existing = _EngineBufferState(window=deque(maxlen=self.max_window_cycles))
            self._engines[key] = existing
        else:
            self._engines.move_to_end(key)
            if excessive_gap:
                # Reset stale rolling history across large cycle discontinuities.
                existing.window.clear()

        existing.window.append(flat_vals)
        existing.last_cycle = ev_cycle
        existing.last_timestamp = ev_ts
        existing.last_flat_values = flat_vals

        return BufferIngestionResult(
            accepted=True,
            disposition="ACCEPTED_CYCLE_GAP_RESET" if excessive_gap else "ACCEPTED",
            engine_key=key,
            cycle=ev_cycle,
            timestamp=ev_ts,
            window_length=len(existing.window),
            cycle_gap=cycle_gap,
            excessive_cycle_gap=excessive_gap,
            stale_age_sec=age_sec,
            rolling_features=self._compute_causal_rolling_features(existing.window),
            evicted_engines=evicted,
        )
