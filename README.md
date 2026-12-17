# SentinelX 2.0

**Predictive maintenance research prototype for aircraft engines and lithium-ion batteries, with CPU edge inference and evidence-grounded diagnostics.**

SentinelX estimates engine remaining useful life (RUL) and battery capacity-based state of health (SOH) from historical sensor observations. It compares models on asset-level holdouts, deploys compact ONNX predictors, tracks sequential advisory health states and provides a local monitoring dashboard with persistent history and a cited diagnostic assistant.

> Research and portfolio project, not a certified aircraft or vehicle safety system. No real-time control, confirmed fault diagnosis or guaranteed maintenance deadline is provided.

## Results at a glance

| Experiment | Measured outcome |
|---|---|
| Engine RUL, official FD001 test | ONNX MLP: **20.51 cycles MAE / 27.01 cycles RMSE** (100 engines, final observed cycle) |
| Battery SOH, held-out CALCE CS2_38 | ONNX MLP: **1.80 pp MAE / 2.69 pp RMSE** (1,025 accepted cycles, one laboratory cell) |
| Engine edge optimization | **42.8× lower median latency** and **59.5% lower steady process RSS** than the Stage 2 ONNX path on the same Windows laptop |
| Resource-limited Linux container | **0.0854 ms p95** single-reading preprocessing and RUL inference at 0.5 CPU / 128 MiB; 9/9 Linux runs across configurations completed without OOM |
| Battery portable bundle | **5,494 bytes** (ONNX plus preprocessing); p95 scaling + inference **0.0544 ms**, excluding raw-window extraction |
| Local regression verification | **87 tests passed** (14 legacy + 73 v2), Windows; existing dependency/export warnings recorded |

The latency measurements describe specific inference paths and workloads, not dashboard, database, RAG, network or complete hybrid pipeline latency. Container limits simulate constrained x86 execution; no embedded ECU or physical EV hardware was tested.

## Architecture

```mermaid
flowchart TB
    subgraph Development["Offline development and evaluation"]
        E["NASA C-MAPSS FD001"] --> T["Engine-level split, training and validation"]
        B["CALCE CS2 laboratory cells"] --> U["Cell-level split, early-window features and training"]
        T --> M["Frozen engine ONNX and NumPy metadata"]
        U --> N["Frozen battery ONNX and NumPy metadata"]
    end
    subgraph Local["Local monitoring application (single worker)"]
        X["Submitted telemetry / development replay"] --> A["FastAPI validation and orchestration"]
        A --> R["Engine RUL + legacy Isolation Forest bridge"]
        A --> S["Battery early-window features + SOH"]
        M --> R
        N --> S
        R --> D["Engine deterministic diagnostic FSM"]
        S --> F["Battery deterministic diagnostic FSM"]
        D --> H["Event history: PostgreSQL or SQLite"]
        F --> H
        H --> V["Browser dashboard"]
        H --> Q["Read-only event context"]
        K["Curated project evidence"] --> G["TF-IDF retrieval / optional Gemini reranking and evidence selection"]
        Q --> G
        G --> V
    end
    M --> I["Separate minimal Linux RUL container"]
```

The lightweight Linux image does **not** contain the hybrid anomaly bridge, battery predictor, database or web application. The hybrid monitoring application runs locally on Windows and uses a separate compatible legacy Python environment for the original Isolation Forest. Missing required evidence must not silently become NORMAL.

## Model evaluation

### Aircraft engine remaining useful life

The 100 FD001 training engines are partitioned into 80 training and 20 validation engines. The official 100 test engines are held out until model and runtime selection. The target is uncapped linear RUL; constant-feature removal and scaling are fitted on training engines only. The CNN uses causal 30-cycle windows with engine boundary isolation.

| Model | Validation MAE (cycles) | Validation RMSE (cycles) |
|---|---:|---:|
| LightGBM | 23.07 | 30.30 |
| PyTorch MLP | **21.85** | **28.21** |
| Causal 1D-CNN | 24.28 | 31.34 |

The MLP was chosen for ONNX export. Dynamic and static INT8 reduced model size but were slower than FP32 on this small network; FP32 was selected using validation results. The held-out LightGBM reference (80 training engines) achieved 19.63 MAE / 26.77 RMSE, slightly better than the frozen MLP on the official final-cycle test. The selection was not changed after testing.

![Engine model and runtime comparison](reports/v2/stage2/accuracy_comparison.png)

### Battery state of health

The capacity increment during a complete discharge is divided by nominal 1.1 Ah capacity to obtain SOH. The predictor uses voltage/current features from the first 600 seconds of discharge (at least 570 s sample coverage) and cycle index; the full-cycle capacity target is not an input. Cumulative workbook exports are chronologically reconciled and duplicate cycles removed.

| Split | Cells | Accepted cycles |
|---|---|---:|
| Train | CS2_35, CS2_36 | 1,828 |
| Validation | CS2_37 | 1,036 |
| Held-out test | CS2_38 | 1,025 |

| Model | Validation MAE (pp) | Held-out MAE (pp) | Held-out RMSE (pp) |
|---|---:|---:|---:|
| Cycle-index linear | 8.80 | 9.14 | 10.67 |
| LightGBM | **0.92** | 1.83 | 3.06 |
| ONNX MLP | 1.25 | **1.80** | **2.69** |

LightGBM remains the validation-selected accuracy model; the MLP is the predesignated portable candidate and achieved 80.3% lower held-out MAE than the cycle-index baseline. Only one laboratory cell was held out, so the result does not establish EV-pack generalization.

![Held-out battery SOH estimates](reports/v2/stage4b/heldout_soh.png)

### Edge inference and diagnostic overhead

| Windows path | Median single-reading (ms) | p95 (ms) | Steady combined RSS (MiB, approximately) |
|---|---:|---:|---:|
| Stage 2 ONNX + pandas/sklearn preprocessing | 1.9392 | 3.5962 | 161.66 |
| Stage 3 ONNX + NumPy preprocessing | **0.0453** | **0.0903** | **65.47** |
| Full hybrid diagnostic path with anomaly subprocess | 25.0306 | 28.9159 | 232.38 |

![Edge preprocessing comparison](reports/v2/stage3/edge_preprocessing_comparison.png)

The engine ONNX graph, external weights and NumPy preprocessor total 25,599 bytes. The measured Linux image itself was about 365 MiB. The full hybrid path trades additional latency/memory for anomaly evidence, sequential validation and diagnostic state.

### Evidence-grounded diagnostic assistant

A curated corpus of project documentation supports local TF-IDF retrieval and extractive answers with citation IDs. Optional Gemini embeddings and LLM evidence selection augment retrieval; the LLM selects existing passages rather than freely generating maintenance instructions. Unavailable providers fall back to local retrieval, and unsupported questions can be declined. A selected event restricts retrieval to its domain and is read-only.

Development smoke evaluation: 14/15 expected first-passage hits and 3/3 unrelated questions abstained. These author-created questions are not an independent accuracy or hallucination benchmark. One online Gemini evidence-selection query also succeeded; no broad external-model performance claim is made.

## Quick start (Windows, Python 3.12, CPU)

No retraining is needed for the dashboard. Saved artifacts are included. Keep the two environments separate to preserve the legacy pickled anomaly model.

```powershell
git clone https://github.com/Gayatri-2630/SentinelX.git
cd SentinelX

py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt scikit-learn==1.9.1 pytest httpx

py -3.12 -m venv .venv-v2
.\.venv-v2\Scripts\python.exe -m pip install -r requirements-v2-stage2.txt -r requirements-v2-stage4b.txt -r requirements-v2-app.txt
```

The v2 scientific dependencies are pinned to the recorded training versions; application dependencies use bounded ranges. The legacy scikit-learn version is pinned in the command for pickle compatibility. Package availability and installation on other platforms may vary.

### 1. Launch the local dashboard (SQLite by default)

```powershell
.\.venv-v2\Scripts\python.exe -m uvicorn src.v2.app.api:app --host 127.0.0.1 --port 8001 --workers 1
```

- Dashboard: http://127.0.0.1:8001
- Interactive API: http://127.0.0.1:8001/docs
- Health: http://127.0.0.1:8001/api/health

Use **Replay engine** to populate the dashboard from its bundled development fixture. For battery replay, obtain the original [CALCE CS2_35 training archive](https://web.calce.umd.edu/batteries/data/CS2_35.zip) from the [dataset provider](https://calce.umd.edu/battery-data) and place it at `data/calce_cs2/CS2_35.zip`. Before starting the server (or in a second terminal), run:

```powershell
.\.venv-v2\Scripts\python.exe -m src.v2.app.battery_replay
```

First preparation parses the archive and creates an ignored label-free cache; subsequent runs reuse it. **Replay battery** records a contiguous block of observed development cycles. A replay is not streaming vehicle telemetry.

### 2. Optional PostgreSQL event store

Docker Desktop must be running in Linux container mode. Stop the dashboard before restarting it with the PostgreSQL environment.

```powershell
if (-not (Test-Path .env.stage6)) {
    "SENTINELX_DB_PASSWORD=$([guid]::NewGuid().ToString('N'))" | Set-Content .env.stage6
}
$env:SENTINELX_DB_PASSWORD = (Get-Content .env.stage6 -Raw).Trim().Split('=',2)[1]
docker compose --env-file .env.stage6 -f compose.monitoring.yml up -d --wait
$env:SENTINELX_DATABASE_URL = "postgresql://sentinelx:$($env:SENTINELX_DB_PASSWORD)@127.0.0.1:55432/sentinelx"
.\.venv-v2\Scripts\python.exe -m src.v2.app.smoke
.\.venv-v2\Scripts\python.exe -m uvicorn src.v2.app.api:app --host 127.0.0.1 --port 8001 --workers 1
```

Reuse the ignored password file for the existing Docker volume. Do not commit credentials. Stop the database with `docker compose --env-file .env.stage6 -f compose.monitoring.yml stop` (retains its data). SQLite and PostgreSQL histories are separate.

### 3. Optional online assistant

Offline operation requires no API key. For online use, set `GEMINI_API_KEY` from your own secured environment, `SENTINELX_GEMINI_MODEL` to a model available to your account, and `SENTINELX_ALLOW_ONLINE=1` before launching the server. Enable the checkbox for individual questions. The server passes question text and knowledge passages to the provider, not raw telemetry or selected event context. Never put credentials in source code or screenshots.

### 4. Separate Linux engine edge image

```powershell
docker build -f Dockerfile.edge -t sentinelx-edge:stage4a .
docker run --rm --read-only --network=none --cpus=0.5 --memory=128m --memory-swap=128m sentinelx-edge:stage4a verify
```

This is offline, non-root RUL inference only. See [Stage 4A](reports/v2/stage4a/STAGE4A_REPORT.md) for resource benchmarking and input examples.

## API and state

| Method | Endpoint | Purpose |
|---|---|---|
| GET | /api/health | Database and model readiness |
| POST | /api/telemetry/engine | Engine reading and advisory diagnostic result |
| POST | /api/telemetry/battery | Battery early-discharge window and advisory state |
| POST | /api/demo/{domain} | Development replay (engine or battery) |
| GET | /api/history | Filtered persistent result history |
| POST | /api/assistant | Cited answer with optional selected-event context |

Each domain has a separate sequential state machine (NORMAL, WATCH, WARNING, CRITICAL, UNKNOWN). Persistence and hysteresis prevent transient readings from immediately escalating or recovering. State is bounded and process-local, resets on restart, and is not restored from event history. The app is intentionally bound to localhost and has no authentication or TLS; do not expose it publicly or use it with confidential production telemetry.

## Tests and reproducibility

On the development laptop, prepare FD001 files under `data/6. Turbofan Engine Degradation Simulation Data Set/`, CALCE archives under `data/calce_cs2/`, and build the Linux edge image before running all integration tests. Raw datasets and replay caches are excluded from Git. Obtain datasets directly from the original providers: [NASA PCoE data repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) and [CALCE battery data](https://calce.umd.edu/battery-data).

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_api.py tests/test_anomaly_detector.py -q
.\.venv-v2\Scripts\python.exe -m pytest tests/v2 -q
```

The [GitHub Actions workflow](.github/workflows/tests.yml) checks the legacy suite, the v2 CPU suite without private datasets (dataset-dependent tests skip; two live Docker integration tests are excluded), and a separate constrained Linux image verification. It is not a substitute for the full local dataset, PostgreSQL and Windows bridge integration tests. Hosted workflow status should be checked in the Actions tab.

| Stage | Source of measurements and exact reproduction commands |
|---|---|
| 1 — Training | [Training report](reports/v2/stage1/STAGE1_REPORT.md) |
| 2 — ONNX & quantization | [Runtime benchmark and locked test](reports/v2/stage2/STAGE2_REPORT.md) |
| 3 — Edge and FSM | [Edge benchmark](reports/v2/stage3/STAGE3_REPORT.md), [state machine specification](reports/v2/stage3/STATE_MACHINE_SPEC.md) |
| 4A — Linux container | [Container report](reports/v2/stage4a/STAGE4A_REPORT.md) |
| 4B — Battery SOH | [Battery report](reports/v2/stage4b/STAGE4B_REPORT.md) |
| 5 — Diagnostic RAG | [RAG report](reports/v2/stage5/STAGE5_REPORT.md) |
| 6 — Application | [App integration report](reports/v2/stage6/STAGE6_REPORT.md) |

## Repository structure

```text
src/
  api.py                  Original API, preserved
  v2/                     Training, ONNX, edge runtime, engine FSM
    battery/              CALCE ingestion, SOH models and diagnostics
    rag/                  Curated corpus, retrieval, optional Gemini
    app/                  Local API, database layer, dashboard, replay
models/v2/                Frozen artifacts and manifests
reports/v2/               Benchmarks, plots, technical reports
tests/v2/                 Contract, regression and integration tests
Dockerfile.edge           Minimal Linux RUL inference image
compose.monitoring.yml    Local PostgreSQL service
```

## Limitations and future work

- FD001 represents simulated engines, not a deployed aircraft fleet.
- Isolation Forest flags unusual readings without ground-truth anomaly labels; fault detection precision, recall, lead time and safety performance are not established.
- Battery evaluation covers four related lab cells, one held-out cell and one discharge protocol; temperature and real EV-pack data are unavailable.
- CPU benchmarks exclude sensor acquisition and are specific to the measured hardware; physical embedded targets require separate evaluation.
- RAG evidence is a small curated corpus and author-created evaluation; it needs broader independent assessment.
- Local application has no production authentication, TLS, multi-worker coordination, streaming broker or cloud deployment. PostgreSQL is local persistence, not a deployed fleet service.

## Original SentinelX

The v1 LightGBM/SHAP API, Dockerfile and original artifacts are preserved. See [v1 documentation](README-v1.md) for its separate results, original API and previously published hosted endpoint (current availability not verified). The v2 dashboard is a local application, not the original hosted API.
