# SentinelX 2.0 — Stage 4A Technical Report: Resource-Constrained Linux Edge Deployment

## 1. Executive Summary & Deployment Scope

Stage 4A deploys the frozen Stage 3 lightweight RUL inference pipeline (NumPy preprocessor + ONNX Runtime FP32 MLP) inside a minimal, hardened, non-root Linux Docker container (`Dockerfile.edge`) and benchmarks its execution on Docker Desktop Linux/WSL2 under explicit cgroup v2 CPU and memory quotas.

To avoid conflating software container experiments with hardware certification or the full Stage 3 hybrid stack, this report separates four concepts strictly:

1. **Lightweight RUL Inference Deployment (In Scope — Containerized):** Uses `Dockerfile.edge` (`edgeuser`, `--read-only`, `--network=none`) with only Python `3.12.16`, `numpy==2.5.5`, and `onnxruntime==1.32.0`, serving frozen artifacts verified against independent SHA-256 checksums (`25,599` bytes total bundle). Produces bit-for-bit identical predictions (`0.0` max absolute error) relative to the Windows `.venv-v2` reference on a frozen `128`-row development-replay fixture.
2. **Full Hybrid Diagnostic Pipeline (Out of Scope for Edge Container):** Stage 3's hybrid diagnostic engine combines ONNX RUL with the legacy scikit-learn Isolation Forest anomaly scorer via `src/v2/anomaly_adapter.py`, whose default subprocess path points to Windows `.venv\Scripts\python.exe`. It is intentionally excluded from `Dockerfile.edge`; when anomaly scoring is queried via `edge_cli.py diagnose-check`, the container deterministically outputs `UNKNOWN` (`ANOMALY_MODEL_UNAVAILABLE_IN_EDGE_CONTAINER`) rather than falsely claiming `NORMAL`.
3. **Docker-Simulated Resource Constraints (Measured Here):** Benchmarks run in Docker Desktop `29.8.2` (`cgroupfs`, cgroup v2) on WSL2 (`Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.41`) atop an Intel i5-12450H Windows 11 laptop. All container configurations—including `0.5` CPU / `128 MiB` RAM—completed `3/3` runs with `ExitCode = 0` and `OOMKilled = false`, recording `~63.5–63.8 MiB` process `VmHWM` (`RssAnon + RssFile`) and `~28.2–28.6 MiB` warm-cache cgroup peak memory (`76.01 MiB` on an isolated cold page-cache run; see Section 5.5).
4. **Actual Embedded Hardware Deployment (Untested):** No ARM/RISC-V target board, NPU/accelerator, bare-metal RTOS, CAN bus interface, or ISO 26262 / hard real-time bounded-latency verification was performed. Results represent x86_64 Linux container behavior under cgroup quotas only.

---

## 2. Docker Environment, Base Digest & Dependency Isolation

### 2.1 Host Daemon & Container Runtime

Captured in `reports/v2/stage4a/docker_environment.json`:

- **Docker Engine / Daemon:** `29.8.2` (`os_type: linux`, `architecture: x86_64`, `ncpu: 12`, `mem_total_bytes: 8,167,563,264` / `~7.61 GiB`, `cgroup_driver: cgroupfs`, `cgroup_version: 2`)
- **Base Image:** `python:3.12-slim` pinned by immutable digest in `Dockerfile.edge`: `python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016`
- **Built Edge Image:** `sentinelx-edge:stage4a` (`sha256:7ee525f09d1abf4f8fbcbab7e12c7cad1751571b483d7ffee08b4e3e079e40ae`)
- **Container Image Size (Full OS + Python + Runtime):** `383,076,693` bytes (`365.33 MiB` binary / `383.08 MB` decimal SI)
- **In-Container OS & Python:** `Linux-6.6.87.2-microsoft-standard-WSL2-x86_64-with-glibc2.41`, `Python 3.12.16`

### 2.2 Locked Packages & Exclusion of Heavy Libraries

`requirements-v2-edge.txt` locks all five direct and transitive Python runtime dependencies (`pip install --no-cache-dir --no-deps -r requirements-v2-edge.txt && pip check` passed with `"No broken requirements found."`):

- `flatbuffers==26.12.11`
- `numpy==2.5.5`
- `onnxruntime==1.32.0`
- `packaging==26.4`
- `protobuf==7.37.0`

Excluded completely: `torch`, `lightgbm`, `pandas`, `scikit-learn`, `joblib`, `fastapi`, `pydantic`, training datasets (`data/`), legacy `.venv` / `.venv-v2`, and Stage 1/2/3 source scripts unrelated to edge inference.

### 2.3 Hardening, Thread Pinning & Offline Verification

Executed with `docker run --rm --read-only --network=none`:

- **Non-Root Identity:** `user = edgeuser`, verified inside container via `os.getuid() == 100` (`is_non_root = true`).
- **Offline / Immutable Rootfs:** Runs with `--network=none` and `--read-only` (and `PYTHONDONTWRITEBYTECODE=1`).
- **Thread Pinning Verification:** `OMP_NUM_THREADS="1"`, `OPENBLAS_NUM_THREADS="1"`, `MKL_NUM_THREADS="1"`, `NUMEXPR_NUM_THREADS="1"`, plus ONNX Runtime `SessionOptions` `intra_op_num_threads=1` and `inter_op_num_threads=1`, all confirmed inside the running container. `/proc/self/status` reported `Threads: 2` (Python interpreter + single ONNX Runtime/OpenBLAS worker thread).
- **Runtime Import Isolation:** `heavy_modules_loaded == []` during both local (`verify`) and containerized execution.

---

## 3. Frozen Artifact Checksums & Size Accounting

Stage 4A never modifies Stage 1–3 artifacts or manifests. Instead, `models/v2/stage4a/expected_checksums.json` records independent expected sizes and SHA-256 digests, verified on every `edge_cli.py` startup:

| Artifact | Size (bytes) | SHA-256 Digest |
| :--- | ---: | :--- |
| `models/v2/stage2/mlp_fp32.onnx` | 8,147 | `f1fb735c760611cde713b291e61d3fd09ad0045aab7a90cf0b55e2c8307546fb` |
| `models/v2/stage2/mlp_fp32.onnx.data` | 13,056 | `c384b12ff7d62da50e6df3ef63c7cd9e01966a9ec0245fffeeba1ec151b2c3df` |
| `models/v2/stage3/edge_preprocessor.json` | 4,396 | `d48bdcbbc7eba961d67fcdf5c12f648c061bf9d38986d693ca392a99b493f33c` |
| **Complete Model & Preprocessor Bundle** | **25,599** | — |
| **Total Docker Image (`sentinelx-edge:stage4a`)** | **383,076,693** | `sha256:7ee525f09d1abf4f8fbcbab7e12c7cad1751571b483d7ffee08b4e3e079e40ae` |

Both the serialized model bundle (`25,599` bytes / `25.00 KiB` / `25.60 KB` SI) and the complete Linux container image (`383,076,693` bytes / `365.33 MiB` / `383.08 MB` SI) are reported separately so serialized model weight size is never confused with container disk footprint or runtime RAM.

---

## 4. Windows vs. Linux Numerical Parity

Numerical parity was checked using `reports/v2/stage4a/dev_replay_fixture.json`, a frozen `128`-row development fixture sampled exclusively from Stage 3 `DEVELOPMENT_REPLAY_UNITS` (Unit 1 cycles 1–64 and Unit 5 cycles 206–269; zero access to `test_FD001.txt`).

- **Predefined Tolerances:** Preprocessing `atol = 1e-6, rtol = 1e-6`; ONNX FP32 predictions `atol = 1e-4, rtol = 1e-5`.
- **Windows Host Scaled Array SHA-256:** `5a4aa29d07957281ec01d4f5f7c4d4f47663bb2b35b4feddbc92844c1a0daeeb`

Results recorded in `reports/v2/stage4a/linux_parity_report.json`:

| Container Configuration | Records | Scaled Bytes SHA-256 Match | Scaled Max Abs Diff | Raw Pred Max Abs Diff | Clipped Pred Max Abs Diff | Passed |
| :--- | ---: | :---: | ---: | ---: | ---: | :---: |
| `linux_unrestricted` | 128 | `true` | `0.0` | `0.0` | `0.0` | **YES** |
| `linux_1cpu_256m` | 128 | `true` | `0.0` | `0.0` | `0.0` | **YES** |
| `linux_0_5cpu_128m` | 128 | `true` | `0.0` | `0.0` | `0.0` | **YES** |

---

## 5. Resource-Constrained Container Benchmarks

### 5.1 Benchmark Protocol

- **Independent Runs:** `3` runs per configuration, each in a fresh process/container. Stopped benchmark containers were preserved and inspected via `docker inspect` for `ExitCode` and `OOMKilled` before explicit `docker rm`.
- **Fixture & Workload:** Identical `128`-row development-replay fixture across all runs:
  - Single-row (`batch=1`): `100` warm-up calls followed by `1,000` timed repetitions (`model_only` and `end_to_end`).
  - Batch (`batch=128`): `20` warm-up calls followed by `200` timed repetitions (`model_only` and `end_to_end`).
- **Timing Boundaries Separated:**
  - `Cold Startup (ms)`: External wall-clock time from `subprocess`/`docker run` launch until probe completion and exit.
  - `Session Init (ms)`: In-process ORT `InferenceSession` + `EdgePreprocessor` initialization time.
  - `Model-Only Inference (ms)`: Pre-scaled `np.ndarray` directly into `session.run(...)`.
  - `End-to-End Inference (ms)`: Raw feature dictionary/array validation, NumPy standardization, ORT `session.run(...)`, and `np.clip(..., 0.0, None)`.
- **Security Flags (All Linux Containers):** `--read-only --network=none` (and default container `edgeuser`, UID `100`).

### 5.2 Aggregate Results (Mean ± SD across 3 Independent Runs)

| Configuration | Runs Succeeded / OOM | Cold Startup (ms) | Session Init (ms) | Model-Only Single p50 / p95 / p99 (ms) | End-to-End Single p50 / p95 / p99 (ms) | Single E2E Throughput (rows/s) | Batch-128 E2E Throughput (rows/s) | Steady `VmRSS` / `VmHWM` (MiB) | Warm-Cache Cgroup `memory.peak` (MiB) | Cgroup `nr_throttled` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `windows_host_reference` | 3/3 (0 OOM) | 1416.38 ± 187.17 | 14.98 ± 2.13 | 0.0248 / 0.0298 / 0.0792 | 0.0571 / 0.0901 / 0.3621 | 15,292.5 ± 838.1 | 112,584.1 ± 20,901.3 | N/A | N/A | N/A |
| `linux_unrestricted` | 3/3 (0 OOM) | 1503.91 ± 44.39 | 5.81 ± 0.79 | 0.0115 / 0.0150 / 0.0387 | 0.0387 / 0.0643 / 0.1417 | 23,148.9 ± 4,209.4 | 135,357.6 ± 30,282.2 | 63.48 / 63.48 ± 0.33 | 28.28 ± 0.17 | 0.00 |
| `linux_1cpu_256m` (`--cpus=1 --memory=256m`) | 3/3 (0 OOM) | 1402.79 ± 28.61 | 5.98 ± 0.73 | 0.0118 / 0.0143 / 0.0417 | 0.0440 / 0.0766 / 0.1795 | 19,681.1 ± 2,802.7 | 135,332.1 ± 7,938.0 | 63.76 / 63.76 ± 0.15 | 28.58 ± 0.23 | 0.00 |
| `linux_0_5cpu_128m` (`--cpus=0.5 --memory=128m`) | 3/3 (0 OOM) | 2373.15 ± 56.43 | 6.92 ± 0.49 | 0.0132 / 0.0157 / 0.0418 | 0.0440 / 0.0854 / 0.2899 | 9,881.6 ± 1,192.6 | 62,305.8 ± 1,855.4 | 63.61 / 63.61 ± 0.23 | 28.23 ± 0.11 | 21.33 |

### 5.3 Individual Run Measurements

All raw per-run figures from `reports/v2/stage4a/container_benchmarks.json`:

| Config | Run | Exit / OOM | Cold Startup (ms) | Init (ms) | MO p50 / p95 / p99 (ms) | E2E p50 / p95 / p99 (ms) | E2E Single (rows/s) | E2E Batch128 (rows/s) | Steady `VmHWM` (MiB) | Cgroup Peak (MiB) | `nr_throttled` (`throttled_usec`) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `windows_host_reference` | 1 | 0 / false | 1629.97 | 17.32 | 0.0286 / 0.0356 / 0.0980 | 0.0654 / 0.0867 / 0.3691 | 14,647.0 | 88,516.0 | N/A | N/A | N/A |
| `windows_host_reference` | 2 | 0 / false | 1338.20 | 14.44 | 0.0238 / 0.0303 / 0.0858 | 0.0538 / 0.0862 / 0.3024 | 16,239.7 | 123,065.1 | N/A | N/A | N/A |
| `windows_host_reference` | 3 | 0 / false | 1280.98 | 13.17 | 0.0221 / 0.0234 / 0.0537 | 0.0522 / 0.0972 / 0.4147 | 14,990.7 | 126,171.0 | N/A | N/A | N/A |
| `linux_unrestricted` | 1 | 0 / false | 1554.33 | 6.04 | 0.0092 / 0.0125 / 0.0194 | 0.0316 / 0.0498 / 0.0815 | 27,919.6 | 154,838.2 | 63.26 | 28.30 | 0 (0) |
| `linux_unrestricted` | 2 | 0 / false | 1470.69 | 6.46 | 0.0131 / 0.0161 / 0.0481 | 0.0434 / 0.0772 / 0.1954 | 19,957.8 | 150,764.8 | 63.33 | 28.44 | 0 (0) |
| `linux_unrestricted` | 3 | 0 / false | 1486.71 | 4.94 | 0.0123 / 0.0164 / 0.0488 | 0.0411 / 0.0659 / 0.1481 | 21,569.3 | 100,469.8 | 63.86 | 28.09 | 0 (0) |
| `linux_1cpu_256m` | 1 | 0 / false | 1383.60 | 6.11 | 0.0119 / 0.0134 / 0.0363 | 0.0400 / 0.0719 / 0.1656 | 21,829.5 | 143,835.0 | 63.62 | 28.80 | 0 (0) |
| `linux_1cpu_256m` | 2 | 0 / false | 1435.67 | 5.19 | 0.0105 / 0.0150 / 0.0509 | 0.0478 / 0.0827 / 0.2431 | 16,510.8 | 128,116.3 | 63.92 | 28.33 | 0 (0) |
| `linux_1cpu_256m` | 3 | 0 / false | 1389.10 | 6.64 | 0.0129 / 0.0145 / 0.0378 | 0.0444 / 0.0750 / 0.1299 | 20,703.0 | 134,045.0 | 63.73 | 28.60 | 0 (0) |
| `linux_0_5cpu_128m` | 1 | 0 / false | 2318.11 | 6.36 | 0.0122 / 0.0134 / 0.0373 | 0.0425 / 0.0751 / 0.2104 | 10,067.6 | 63,924.8 | 63.43 | 28.32 | 20 (984,746) |
| `linux_0_5cpu_128m` | 2 | 0 / false | 2370.45 | 7.15 | 0.0125 / 0.0146 / 0.0393 | 0.0403 / 0.0711 / 0.1834 | 10,970.3 | 60,281.2 | 63.86 | 28.11 | 23 (1,093,018) |
| `linux_0_5cpu_128m` | 3 | 0 / false | 2430.87 | 7.26 | 0.0151 / 0.0190 / 0.0489 | 0.0493 / 0.1100 / 0.4759 | 8,606.9 | 62,711.3 | 63.53 | 28.25 | 21 (1,029,546) |

### 5.4 Benchmark Charts

- `reports/v2/stage4a/latency_and_throughput_comparison.png`
- `reports/v2/stage4a/memory_and_footprint_comparison.png`

### 5.5 Key Engineering Observations

1. **Process `VmHWM` (~63.6 MiB) vs. Cgroup `memory.peak` (~28.3 MiB warm / 76.01 MiB cold):** Empirical kernel inspection inside `sentinelx-edge:stage4a` (`--cpus=1 --memory=256m`) resolves the gap between process `VmHWM` and cgroup `memory.peak`:
   - `/proc/self/status` `VmHWM` counts the **full per-process resident set (`RssAnon + RssFile`)** mapped into the process address space (`60.18 MiB = 24.39 MiB RssAnon + 34.38 MiB RssFile` immediately after ORT load; `~63.5–63.8 MiB` after warm-up allocations).
   - Because each benchmark run executed `docker run ... verify` (Step 1) immediately before `docker run ... container_bench_probe` (Step 2) on the same read-only overlayfs image layer, the clean `file`-backed shared-library and Python pages (`libonnxruntime.so`, `glibc`, `numpy`, `libpython`) were **already cached in the Linux host page cache** and charged to the earlier container/overlayfs lowerdir (`file = 0` bytes charged to a warm subsequent container, leaving `cgroup memory.peak = 25.70 MiB`: `24.47 MiB anon + 0.93 MiB kernel`; `~28.2–28.6 MiB` after benchmark allocations).
   - Conversely, on an **isolated cold page-cache container**, cgroup v2 charges both anonymous and clean file-backed page-cache pages, measuring **`cgroup memory.peak = 76.01 MiB` (`79,699,968` bytes = `24.46 MiB anon + 50.26 MiB file + 1.15 MiB kernel`)**.
   - Therefore, one must **not** claim the entire runtime fits in `~28 MiB` on a cold cache: total resident process demand is `~60–64 MiB` (`VmHWM`) and cold single-container cgroup peak reaches `~76 MiB` (`memory.stat` anon + file + kernel), though all runs still remain well below the `128 MiB` cgroup limit (`OOMKilled = false` on all runs).
2. **CFS Throttling Impact at `0.5` CPU:** `1 CPU / 256 MiB` saw zero CPU throttling (`nr_throttled = 0`) and matched the unrestricted Linux baseline within noise (`~1.40 s` cold startup, `135.3k` batch-128 rows/s, `0.0766 ms` single e2e p95). Reducing CPU quota to `0.5` CPU (`50000 100000` in `cpu.max`) introduced `20–23` throttled CFS periods (`985–1,093 ms` total throttled duration per run), raising cold container startup to `2.37 s` (+69%), increasing single e2e p99 latency to `0.2899 ms`, and cutting batch-128 throughput in half (`135,332 -> 62,306 rows/s`), while still holding single-reading steady-state p95 under `0.09 ms`.
3. **Linux vs. Windows Startup & Per-Call Overhead:** Inside WSL2 Linux, ORT session initialization was ~`2.5x` faster (`5.8–6.9 ms` vs. `15.0 ms` on Windows host) and unrestricted single-row e2e p50 latency was faster (`0.0387 ms` vs. `0.0571 ms`), while cold container startup (`~1.4–1.5 s` at `>=1 CPU`) reflects Docker container creation overhead plus Python process import.

---

## 6. Hybrid Diagnostic Compatibility & Portable Follow-Up

Inspection of `src/v2/anomaly_adapter.py` confirmed that Stage 3's persistent anomaly bridge invokes `DEFAULT_LEGACY_PYTHON = REPO_ROOT / ".venv" / "Scripts" / "python.exe"` and unpickles `models/iforest.joblib` created under scikit-learn `1.9.1`. This bridge is Windows-path-coupled and depends on `scikit-learn`/`joblib`, so it cannot run unmodified inside the minimal `numpy` + `onnxruntime` Linux image.

In Stage 4A:
- `python -m src.v2.edge_cli diagnose-check` enforces fail-safe degraded semantics: it runs ONNX RUL inference normally and explicitly emits state `UNKNOWN` with `reason_codes = ["ANOMALY_MODEL_UNAVAILABLE_IN_EDGE_CONTAINER"]` and `anomaly_available = false`. Missing anomaly evidence is never coerced to `NORMAL`.
- **Proposed Portable Hybrid Architecture (Future Stage, Not Implemented Here):** Keep `Dockerfile.edge` focused on lightweight ONNX RUL telemetry, and deploy full anomaly detection either as (a) an optional separate container/sidecar pinning the matching Linux `scikit-learn` runtime (or re-exporting/refitting the anomaly detector cleanly without `InconsistentVersionWarning`), or (b) exporting anomaly scoring to a dependency-free format (e.g., ONNX via `skl2onnx`) verified offline before integration.

---

## 7. Automated Testing & Regression Results

All automated test suites ran cleanly after the final file edits with zero skipped Docker tests:

- **Legacy Suite (`.venv`):**
  ```powershell
  .\.venv\Scripts\python.exe -m pytest tests/test_api.py tests/test_anomaly_detector.py -v
  ```
  Result: **`14 passed, 1 warning`**

- **Stage 1–4A v2 Suite (`.venv-v2`):**
  ```powershell
  .\.venv-v2\Scripts\python.exe -m pytest tests/v2 -v
  ```
  Result: **`37 passed, 6 warnings`** (includes all `6` Stage 4A tests in `tests/v2/test_stage4a_edge_container.py`, running `edge_cli.py` locally and executing live `--read-only --network=none` `sentinelx-edge:stage4a` Docker runs).

---

## 8. Limitations

1. **Docker Desktop / WSL2 Emulation vs. Target Edge Hardware:** Measurements reflect Docker Desktop on a Windows 11 x86_64 host with WSL2 Linux (`Linux-6.6.87.2-microsoft-standard-WSL2`), not embedded ARM64 boards, industrial gateways, or automotive ECUs.
2. **CPU-Bound Latency Sensitive to CFS Period Quotas:** Under `0.5` CPU (`50 ms` quota per `100 ms` period), bursty workloads and cold startup incur CFS throttling (`20–23` events, `~1 s` wait), producing a batch-128 e2e p99 tail near `50 ms` (`49.7–51.1 ms` vs. `1.4–2.9 ms` at `>=1` CPU) due to Linux scheduler quota replenishment boundaries.
3. **Lightweight RUL Scope Only in Container:** Full hybrid (`RUL + Isolation Forest`) diagnostics are unavailable inside `sentinelx-edge:stage4a` and intentionally remain on the Windows host (`UNKNOWN` returned by `diagnose-check`).
4. **Full Image Disk Size:** While the ONNX model + JSON preprocessor bundle is `25,599` bytes (`25.00 KiB`), CPython + `glibc` + NumPy + ONNX Runtime (`libonnxruntime`) yields a `365.33 MiB` (`383.08 MB` decimal SI / `383,076,693`-byte) image.

---

## 9. Exact Reproduction Commands

Build the hardened image (requires Docker Desktop Linux containers running):
```powershell
docker build -f Dockerfile.edge -t sentinelx-edge:stage4a .
```

Verify checksums, non-root UID, offline/read-only execution, and thread pinning:
```powershell
docker run --rm --read-only --network=none sentinelx-edge:stage4a verify
```

Run sample single-reading prediction, `diagnose-check` (`UNKNOWN` semantics), and bounded fixture replay:
```powershell
docker run --rm --read-only --network=none --cpus=1 --memory=256m sentinelx-edge:stage4a predict --fixture reports/v2/stage4a/dev_replay_fixture.json --limit 5
docker run --rm --read-only --network=none --cpus=1 --memory=256m sentinelx-edge:stage4a diagnose-check --fixture reports/v2/stage4a/dev_replay_fixture.json --limit 3
docker run --rm --read-only --network=none --cpus=0.5 --memory=128m sentinelx-edge:stage4a replay --fixture reports/v2/stage4a/dev_replay_fixture.json --max-rows 20
```

Re-run Stage 4A parity and multi-run resource benchmarks:
```powershell
.\.venv-v2\Scripts\python.exe -m src.v2.benchmark_stage4a
```

Run all legacy and v2 automated tests:
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_api.py tests/test_anomaly_detector.py -v
.\.venv-v2\Scripts\python.exe -m pytest tests/v2 -v
```

---

## 10. File Inventory (Stage 4A)

### Created Files
- `Dockerfile.edge` — Minimal `python:3.12-slim` (digest-pinned) non-root Linux edge runtime image.
- `Dockerfile.edge.dockerignore` — Build context allowlist excluding `.venv*`, `data/`, legacy models, Stage 1/2/3 training/bench scripts, and Git metadata.
- `requirements-v2-edge.txt` — Locked direct and transitive edge runtime requirements (`flatbuffers==26.12.11`, `numpy==2.5.5`, `onnxruntime==1.32.0`, `packaging==26.4`, `protobuf==7.37.0`).
- `models/v2/stage4a/expected_checksums.json` — Independent SHA-256 & byte-size manifest for frozen ONNX/JSON artifacts.
- `src/v2/edge_cli.py` — Offline containerized CLI (`verify`, `predict`, `replay`, `diagnose-check`).
- `src/v2/container_bench_probe.py` — In-container/host benchmark probe reading `/proc/self/status` and cgroup v2 telemetry.
- `src/v2/benchmark_stage4a.py` — Host benchmark orchestrator, Windows-vs-Linux parity validator, container inspect recorder, and chart generator.
- `tests/v2/test_stage4a_edge_container.py` — 6 automated unit + live Docker container integration tests.
- `reports/v2/stage4a/dev_replay_fixture.json` — 128-row frozen development-replay fixture (`DEVELOPMENT_REPLAY_UNITS` only).
- `reports/v2/stage4a/docker_environment.json` — Recorded Docker daemon, base digest, installed package list, and in-container environment checks.
- `reports/v2/stage4a/linux_parity_report.json` — Windows host vs. Linux container preprocessing and prediction parity results.
- `reports/v2/stage4a/container_benchmarks.csv` — Aggregate benchmark summary across host and container resource configurations.
- `reports/v2/stage4a/container_benchmarks.json` — Full multi-run benchmark telemetry (`individual_runs` + aggregate statistics).
- `reports/v2/stage4a/latency_and_throughput_comparison.png` — Latency and throughput comparison chart.
- `reports/v2/stage4a/memory_and_footprint_comparison.png` — Memory footprint and image/bundle size comparison chart.
- `reports/v2/stage4a/STAGE4A_REPORT.md` — This Stage 4A technical report.

### Preserved Unchanged
- `Dockerfile`, `.dockerignore`, `src/api.py`, `models/iforest.joblib`, `models/lgb_rul.txt`, `README.backup.md`, `.venv`, `.venv-v2`, Stage 1–3 artifacts and reports, and `data/test_FD001.txt` (untouched and never accessed in Stage 4A).
