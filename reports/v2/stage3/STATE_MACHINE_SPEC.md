# SentinelX 2.0 — Stage 3 Diagnostic State Machine Specification

**Disclaimer:** All thresholds, persistence counts, and hysteresis margins documented below are **illustrative experimental configurations** for research/portfolio diagnostic demonstrations. They were **not** tuned on `test_FD001.txt` or the Isolation Forest's reserved `final_test_units`, and make no confirmed fault-detection, predictive lead-time, or safety-certification claims.

---

## 1. States

| State | Rank | Meaning |
|---|---:|---|
| `NORMAL` | 0 | Fresh, valid telemetry; both models healthy; RUL above watch thresholds; no anomaly flags or sensor-range warnings. |
| `WATCH` | 1 | Early/transient alert: transient anomaly flag (`1–2` cycles), `1` sensor-range warning, or `RUL <= 75.0` cycles for `>= 2` consecutive cycles. |
| `WARNING` | 2 | Sustained alert: `RUL <= 45.0` (`>= 2` cycles), persistent anomaly (`>= 3` cycles), persistent range warnings (`>= 2` warnings for `>= 2` cycles), or contradictory high-RUL + persistent anomaly. |
| `CRITICAL` | 3 | Severe degradation indicator: `RUL <= 20.0` (`>= 2` cycles), `RUL <= 30.0` + anomaly (`>= 3` cycles), or severe multi-sensor range breach (`>= 5` warnings for `>= 2` cycles with anomaly or `RUL <= 45.0`). |
| `UNKNOWN` | N/A | Invalid/stale telemetry, missing/failed RUL or anomaly model (under `require_all_models=true`), or recovering from `UNKNOWN`. Never silently reported as `NORMAL`. |

---

## 2. Priority & Complete State Transition Table

| Priority | Trigger Condition | Current State | Next State | Persistence / Counter Effect | Key Reason Codes |
|---:|---|---|---|---|---|
| 1 | Duplicate, conflicting duplicate, out-of-order cycle, non-monotonic timestamp, or future-skewed timestamp | Any | **Unchanged** | **Unchanged** (rejected events never advance persistence) | `IGNORED_DUPLICATE`, `REJECTED_CONFLICTING_DUPLICATE`, `REJECTED_OUT_OF_ORDER`, `REJECTED_NON_MONOTONIC_TIMESTAMP`, `REJECTED_FUTURE_TIMESTAMP` |
| 2 | Invalid schema/non-finite value or stale timestamp (`age > 30.0 s`) | Any | `UNKNOWN` | Alert streaks paused/not incremented; `recovery_clean_streak = 0`, `unknown_recovery_streak = 0` | `INVALID_TELEMETRY`, `STALE_TELEMETRY` |
| 3 | Excessive cycle gap (`cycle - last_cycle > 5`) on valid fresh event | Any (except `UNKNOWN` lock) | Re-evaluated after streak reset | **All consecutive streaks & rolling buffer reset to 0** before evaluating current reading | `EXCESSIVE_CYCLE_GAP_RESET` |
| 4 | RUL inference failure OR (`require_all_models=true` and anomaly scorer unavailable/crashed/timed out) | Any | `UNKNOWN` | Sets `unknown_lock = true`; `recovery_clean_streak = 0`, `unknown_recovery_streak = 0` | `RUL_INFERENCE_FAILED`, `ANOMALY_MODEL_INCOMPATIBLE`, `BRIDGE_TIMEOUT`, `BRIDGE_CRASHED`, `BRIDGE_UNAVAILABLE` |
| 5 | Valid fresh complete-evidence event while `unknown_lock == true` (`unknown_recovery_streak < 2`) | `UNKNOWN` | `UNKNOWN` | `unknown_recovery_streak += 1` | `RECOVERING_FROM_UNKNOWN` |
| 6 | Valid fresh complete-evidence event reaching `unknown_recovery_streak >= 2` | `UNKNOWN` | Candidate (`NORMAL`–`CRITICAL`) | Clears `unknown_lock = false`; evaluates current evidence | `RECOVERED_FROM_UNKNOWN` |
| 7 | Candidate severity rank > current severity rank | `NORMAL`–`WARNING` | Candidate (`WATCH`–`CRITICAL`) | Escalates immediately; `recovery_clean_streak = 0` | `PERSISTENT_*`, `TRANSIENT_ANOMALY_FLAG`, `CONTRADICTORY_HIGH_RUL_PERSISTENT_ANOMALY` |
| 8 | Candidate severity rank == current severity rank | `NORMAL`–`CRITICAL` | Current state | `recovery_clean_streak = 0` | `HEALTHY_WITHIN_THRESHOLDS` or active alert reason |
| 9 | Candidate rank < current rank, **hysteresis margin NOT met** | `WATCH`–`CRITICAL` | Current state (held) | `recovery_clean_streak = 0` | `HYSTERESIS_MARGIN_NOT_MET` |
| 10 | Candidate rank < current rank, hysteresis margin met (`1–2` cycles) | `WATCH`–`CRITICAL` | Current state (held) | `recovery_clean_streak += 1` | `HYSTERESIS_HOLD` |
| 11 | Candidate rank < current rank, hysteresis margin met for `3` consecutive cycles | `CRITICAL` / `WARNING` / `WATCH` | **Step down 1 level** (`WARNING` / `WATCH` / `NORMAL`) | `recovery_clean_streak = 0` | `HYSTERESIS_STEP_DOWN_TO_*` |

---

## 3. Hysteresis Margins, Conflicting Outputs, and Eviction/Reset Policy

- **Hysteresis margins (`+5.0` cycles):**
  - Stepping down from `CRITICAL`: requires `RUL > 25.0`, no low-RUL+anomaly combo (`RUL <= 35.0` & anomaly), and `< 5` range warnings for `3` consecutive cycles.
  - Stepping down from `WARNING`: requires `RUL > 50.0`, `is_anomaly == false`, and `< 2` range warnings for `3` consecutive cycles.
  - Stepping down from `WATCH`: requires `RUL > 80.0`, `is_anomaly == false`, and `0` range warnings for `3` consecutive cycles.
- **Conflicting model outputs:**
  - High RUL (`> 100.0` cycles) with persistent anomaly flags (`>= 3` cycles) or persistent range warnings (`>= 2` warnings for `>= 2` cycles) escalates to `WARNING` with `CONTRADICTORY_HIGH_RUL_PERSISTENT_ANOMALY` (never suppressed as `NORMAL`).
  - Low RUL (`<= 30.0` cycles) without an anomaly flag annotates `LOW_RUL_WITHOUT_ANOMALY_FLAG` and still escalates via RUL persistence.
- **Eviction and reset consistency:**
  - `SequentialTelemetryBuffer` enforces LRU eviction at `max_engines = 64` and `max_window_cycles = 30`.
  - When an engine is evicted or explicitly reset (`reset_engine` / `reset_all`), `DiagnosticEngine` atomically deletes its telemetry buffer, RUL prediction history, persistence counters, hysteresis counters, and FSM state so re-introduced engines never inherit stale state.
