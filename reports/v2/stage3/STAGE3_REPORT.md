# SentinelX 2.0 — Stage 3 Technical Report

**Scope:** Lightweight NumPy Edge Runtime, Sequential Telemetry Processing, Persistent Legacy Anomaly Bridge, and Stateful Deterministic Diagnostic Engine  
**Baseline Commit:** `e13dc90` (`feature/sentinelx-2.0`)  
**Environment:** Windows (`Windows-11-10.0.26200-SP0`), Python `3.12.10` (`.venv` untouched; `.venv-v2` untouched with zero package installs in Stage 3), Intel Core i5-12450H, `16 GB` RAM

---

## 1. Lightweight NumPy Edge Preprocessor & Parity

- **Artifact exported without refitting:** `models/v2/stage3/edge_preprocessor.json` (`4,396` B) converted from frozen `models/v2/stage1/preprocessing.joblib` (`1,992` B, SHA-256 `fa2af98141731278d60d0f0e6bb71c3ee5ba95f2d0db61456de84fa764825e4b`).
- **Runtime dependency audit:** Verified via isolated subprocess (`sys.modules` assertions) that `EdgeOnnxRulPredictor` (`src/v2/edge_runtime.py`) + `NumpyEdgePreprocessor` (`src/v2/edge_preprocessing.py`) require **only standard Python, NumPy, and ONNX Runtime** — zero `pandas`, `scikit-learn`, `torch`, `joblib`, or `lightgbm`.
- **Parity on `4,070` Stage 1 validation rows (`reports/v2/stage3/edge_preprocessing_parity.json`):**
  - **Preprocessing parity** (`atol=1e-6`, `rtol=1e-6`, vs. `Stage1Preprocessor`): batch `max_abs_diff = 0.0`, single-64 `max_abs_diff = 0.0` (**PASSED**).
  - **ONNX prediction parity** (`atol=1e-4`, `rtol=1e-5`, vs. Stage 2 `OnnxRulPredictor`): raw `max_abs_diff = 0.0`, clipped `max_abs_diff = 0.0`, single-64 `max_abs_diff = 0.0` (**PASSED**).

---

## 2. Anomaly Scorer Compatibility & Persistent `.venv` Bridge

- **Cross-version finding:** Loading `models/sentinelx_anomaly_detector.joblib` (pickled in `.venv` under `scikit-learn==1.9.1`) inside `.venv-v2` (`scikit-learn==1.10.0`) fails with `InconsistentVersionWarning` followed by `TypeError: __cinit__() takes exactly 4 positional arguments (3 given)` in `sklearn/tree/_tree.pyx`.
- **Resolution without modifying `.venv` or retraining:**
  - `DirectAnomalyScorer` (`src/v2/anomaly_adapter.py`) catches the incompatibility cleanly and emits `available=False, error_code="ANOMALY_MODEL_INCOMPATIBLE"`.
  - `PersistentBridgeAnomalyScorer` (`src/v2/anomaly_adapter.py`) manages a persistent JSON-lines subprocess (`src/v2/anomaly_bridge_worker.py`) executing inside the untouched `.venv\Scripts\python.exe` against the untouched `models/sentinelx_anomaly_detector.joblib` (frozen threshold `-0.0692088910956446`). Includes `request_id` matching, bounded `startup_timeout_sec=15.0` / `request_timeout_sec=2.0`, `BRIDGE_TIMEOUT` / `BRIDGE_CRASHED` handling, and recursive Windows `venvlauncher.exe` process-tree cleanup.
  - **Important dependency note:** While the ONNX RUL edge path is completely free of `scikit-learn` and `pandas`, the **complete hybrid diagnostic pipeline still depends on `scikit-learn` and `pandas`** via the Isolation Forest bridge child process.

---

## 3. Isolated Multi-Run Benchmarks (`3` Independent Runs, `4` Threads, `2 ms` RSS Polling)

Executed via `src/v2/benchmark_edge_preprocessing.py` and `src/v2/benchmark_stage3_worker.py` (`100` warm-ups + `1,000` single-reading repetitions; `20` warm-ups + `200` batch-128 repetitions for ONNX-only, `10 × 128` stream events for Hybrid):

| Pipeline | Single p50 ± SD (ms) | Single p95 ± SD (ms) | Single p99 (ms) | Single Throughput (samples/s) | Steady Parent RSS (MB) | Bridge Child Tree RSS (MB) | Sampled Peak Combined RSS (MB) | Complete Bundle (B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage2_onnx_fp32` (`pandas+sklearn+joblib`) | 1.9392 ± 0.1003 | 3.5962 ± 0.1760 | 4.6590 | 464.9 | 161.66 | 0.00 | 161.66 | 23,195 |
| **`stage3_edge_onnx_fp32` (`NumPy+ORT only`)** | **0.0453 ± 0.0067** | **0.0903 ± 0.0126** | **0.2055** | **19,096.2** | **65.47** | **0.00** | **65.47** | 25,599 |
| `stage3_hybrid_diagnostic` (Edge + Bridge + FSM) | 25.0306 ± 0.3116 | 28.9159 ± 0.5539 | 34.8178 | 41.7 | 66.08 | 166.30 | 232.50 | 2,323,081 |

**Key benchmark observations:**
1. Replacing `pandas + scikit-learn + joblib` with `NumpyEdgePreprocessor` accelerated single-reading end-to-end ONNX RUL inference by **42.8× (`p50`) / 39.8× (`p95`)** (`1.94 ms -> 0.045 ms`) and reduced process RSS by **`96.2 MB`** (`161.66 MB -> 65.47 MB`).
2. Adding the legacy `IsolationForest(n_estimators=200)` `.venv` bridge raises single-event latency to **`25.03 ms` (`p50`) / `28.92 ms` (`p95`)** and total combined memory to **`232.50 MB`** (`66.08 MB` parent + `166.30 MB` child process tree comprising the `4.25 MB` Windows `venvlauncher.exe` stub and `~162 MB` Python worker).

---

## 4. Sequential Telemetry Buffer & Deterministic State Machine

- **Telemetry buffer (`src/v2/telemetry.py`):** Bounded `OrderedDict` LRU engine capacity (`max_engines=64`) and per-engine causal `deque(maxlen=30)`. Rejects invalid/non-finite telemetry, exact duplicates (`IGNORED_DUPLICATE`), conflicting duplicates (`REJECTED_CONFLICTING_DUPLICATE`), out-of-order cycles (`REJECTED_OUT_OF_ORDER`), non-monotonic timestamps (`REJECTED_NON_MONOTONIC_TIMESTAMP`), excessive future skew (`REJECTED_FUTURE_TIMESTAMP`), and stale readings (`REJECTED_STALE_TELEMETRY`) without advancing diagnostic persistence counters. Excessive cycle gaps (`> 5`) reset consecutive streaks cleanly (`ACCEPTED_CYCLE_GAP_RESET`).
- **Deterministic FSM (`src/v2/diagnostics.py`, `models/v2/stage3/diagnostic_config.json`, `reports/v2/stage3/STATE_MACHINE_SPEC.md`):**
  - 5 states: `NORMAL`, `WATCH`, `WARNING`, `CRITICAL`, `UNKNOWN`.
  - Experimental non-test-tuned thresholds (`RUL <= 75 / 45 / 20`, `+5` cycle hysteresis, `3`-cycle clean recovery step-down, `2`-cycle `UNKNOWN` recovery gate, strict `require_all_models=true`).
  - Atomic eviction/reset clears telemetry window, RUL history, persistence counters, and FSM state together.

---

## 5. Partition Overlap & Development Replay Evaluation

- **Identified partition overlap (`FD001`):**
  - `Stage 1 val (20)` ∩ `Anomaly train (60)` = `0` engines.
  - `Stage 1 val (20)` ∩ `Anomaly val (20)` = **`10` engines (`[1, 5, 11, 34, 40, 46, 54, 74, 81, 84]`)** — designated strictly as **`DEVELOPMENT REPLAY` engines** (already used in Stage 1 validation or Isolation Forest validation threshold calibration; **not** an independent final-test partition).
  - `Stage 1 val (20)` ∩ `Anomaly final_test (20)` = `10` engines (`[13, 19, 23, 31, 32, 45, 71, 77, 78, 91]`) — excluded from Stage 3 replay tuning. `test_FD001.txt` was never accessed.
- **Replay scenarios (`src/v2/replay.py`, `reports/v2/stage3/replay_scenarios_summary.json`, `diagnostic_events_sample.jsonl`):**
  1. `1_normal_sequential` (recorded dev engine 1, 40 cycles): all `NORMAL`, mean `27.58 ms/event`.
  2. `2_persistent_lifecycle_progression` (recorded dev engine 5, 269 cycles): `NORMAL (c1, RUL 210.1) -> WATCH (c199, RUL 59.5) -> WARNING (c228, RUL 38.0) -> CRITICAL (c246, RUL 14.7)`; `8` anomaly flags.
  3. `3_transient_anomaly_recovery` *(synthetic fault injection)*: `NORMAL -> WATCH (3 cycles) -> NORMAL`.
  4. `4_invalid_reading_unknown` *(synthetic fault injection)*: `NORMAL -> UNKNOWN (NaN) -> UNKNOWN (recovering) -> NORMAL`.
  5. `5_duplicate_and_ordering` *(synthetic fault injection)*: verifies all duplicate/out-of-order/non-monotonic/gap dispositions without corrupting state.
  6. `6_interleaved_engines` (recorded dev engines 1 & 11): independent `NORMAL` and `CRITICAL` states maintained concurrently.
  7. `7_persistent_recovery` *(synthetic fault injection)*: `WATCH -> WARNING -> WATCH -> NORMAL` via `+5` cycle hysteresis & 3-cycle clean recovery.
  8. `8_inference_failure_degraded` *(synthetic/env failure)*: `.venv-v2` `DirectAnomalyScorer` fails with `ANOMALY_MODEL_INCOMPATIBLE` -> `UNKNOWN`.

---

## 6. Automated Test Results

- **Legacy v1 suite (`.venv`):** **`14 passed, 1 warning`** in `9.93s` (`tests/test_api.py`, `tests/test_anomaly_detector.py`).
- **Stage 1 + Stage 2 + Stage 3 v2 suite (`.venv-v2`):** **`31 passed, 6 warnings`** in `61.60s` (`tests/v2/test_edge_preprocessing.py`, `test_telemetry_buffer.py`, `test_diagnostic_engine.py`, plus all Stage 1 & Stage 2 tests; the 6 `InconsistentVersionWarning` warnings come from `DirectAnomalyScorer` intentionally exercising the `1.9.1 -> 1.10.0` anomaly unpickle failure test).

---

## 7. Known Limitations

- **No confirmed fault-detection accuracy:** `FD001` provides no ground-truth anomaly labels; anomaly flags and diagnostic state transitions are descriptive/experimental only and do not establish false-positive rates or maintenance lead time.
- **Hybrid latency/memory cost:** While pure-NumPy ONNX RUL runs in `0.045 ms` (`65.5 MB`), integrating the legacy `IsolationForest` via `.venv` JSON-lines bridge adds `~25 ms` per event and `~166 MB` child RSS.
- **Synthetic replay timestamps:** C-MAPSS contains integer cycles only; replay timestamps are generated by an injectable `synthetic_replay_clock` and do not reflect real-time automotive bus jitter or hardware timing.
- **Memory sampling granularity:** `psutil` RSS polling at `2.0 ms` may miss shorter allocation spikes.

---

## 8. Files Created

- **Code (`src/v2/`):** `edge_preprocessing.py`, `edge_runtime.py`, `telemetry.py`, `anomaly_bridge_worker.py`, `anomaly_adapter.py`, `diagnostics.py`, `replay.py`, `benchmark_stage3_worker.py`, `benchmark_edge_preprocessing.py`
- **Artifacts (`models/v2/stage3/`):** `edge_preprocessor.json`, `sensor_ranges_fd001.json`, `diagnostic_config.json`
- **Reports (`reports/v2/stage3/`):** `edge_preprocessing_parity.json`, `edge_preprocessing_benchmark.csv`, `edge_preprocessing_benchmark.json`, `edge_preprocessing_comparison.png`, `replay_scenarios_summary.json`, `diagnostic_events_sample.jsonl`, `STATE_MACHINE_SPEC.md`, `STAGE3_REPORT.md`
- **Tests (`tests/v2/`):** `test_edge_preprocessing.py`, `test_telemetry_buffer.py`, `test_diagnostic_engine.py`
- **Modified:** None of Stage 1, Stage 2, legacy APIs, `Dockerfile`, `.venv`, `.venv-v2` packages, or `README.backup.md` were altered.

---

## 9. Exact Reproduction Commands

```powershell
# 1. Export portable edge preprocessor and verify preprocessing + ONNX prediction parity
.\.venv-v2\Scripts\python.exe -m src.v2.edge_preprocessing

# 2. Run 8-scenario FD001 development replay demonstration
.\.venv-v2\Scripts\python.exe -m src.v2.replay --rate-hz 0

# 3. Run multi-run isolated Stage 3 edge & hybrid diagnostic benchmarks
.\.venv-v2\Scripts\python.exe -m src.v2.benchmark_edge_preprocessing

# 4. Run legacy tests (.venv) and all Stage 1-3 tests (.venv-v2)
.\.venv\Scripts\python.exe -m pytest tests/test_api.py tests/test_anomaly_detector.py -v
.\.venv-v2\Scripts\python.exe -m pytest tests/v2 -v
```
