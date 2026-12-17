# Stage 6 — Local integrated monitoring application

## Scope

The project now has a separate FastAPI application for aircraft engine RUL and
battery SOH, diagnostic event persistence, a local browser dashboard, and the
Stage 5 evidence assistant. The frozen models and existing API remain unchanged.
The dashboard is designed for local development, not a deployed fleet or a
vehicle control system.

## Architecture

- Engine observations go to the existing NumPy/ONNX FP32 RUL predictor and
  Stage 3 diagnostic engine with the persistent legacy Isolation Forest bridge.
  If that scorer is unavailable, missing evidence is handled by the existing
  UNKNOWN logic. The Windows hybrid path is not the minimal Stage 4A image.
- Battery observations supply a signed-current early-discharge window and
  cycle index. The app checks the approximate training current protocol and
  initial voltage, then calls the frozen NumPy/ONNX SOH model. It reuses the
  separate battery FSM; invalid evidence becomes UNKNOWN.
- Frozen ONNX/preprocessing digests are checked before loading. Model startup
  status is exposed in health; failure degrades the affected domain.
- Each event is persisted in a transaction using parameterized SQL, with
  raw submitted telemetry and the result stored separately. History exposes
  results only. SQLite is the default local database; PostgreSQL is explicit
  via an environment URL and never silently falls back if unavailable.
- The diagnostic state is process-local and bounded, not reconstructed from
  history. Event results include a run ID and source. Requests are serialized
  around state mutation and database write; write failure resets affected
  volatile state. Replay assets are unique and separate from submitted assets.
- Assistant context is a read-only allowlist of stored domain/state/metric.
  Offline extraction is default; Gemini calls can be enabled explicitly.
  Questions and knowledge passages may be sent externally in online mode;
  raw telemetry and event context are not included in provider requests.

## Files

- `src/v2/app/{api,service,store,smoke}.py`: API, orchestration, storage,
  real-model smoke command.
- `src/v2/app/static/`: HTML/CSS/JS, local dashboard with health indicators,
  development-replay buttons, charts, inspection table and cited assistant.
- `requirements-v2-app.txt`: incremental application dependencies (bounded
  version ranges, not a full exact environment lock).
- `compose.monitoring.yml`: local PostgreSQL with persistent named volume and
  healthcheck, published only on localhost.
- `tests/v2/test_stage6_app.py`: mocked-predictor contract tests using real
  SQLite, HTTP test client, real project fixture and offline retrieval.

## Run locally on Windows PowerShell

Run from repository root using the existing Stage 1–5 environment.

```powershell
.\.venv-v2\Scripts\python.exe -m pip install -r requirements-v2-app.txt
.\.venv-v2\Scripts\python.exe -m pytest tests/v2/test_stage6_app.py -q
.\.venv-v2\Scripts\python.exe -m src.v2.app.smoke
.\.venv-v2\Scripts\python.exe -m uvicorn src.v2.app.api:app --host 127.0.0.1 --port 8001 --workers 1
```

Open http://127.0.0.1:8001. The OpenAPI explorer is at /docs.
Battery replay requires the ignored local `data/calce_cs2/CS2_35.zip` archive.
It reads early-discharge windows from the earliest named training workbook
and does not import measured capacity or labels into inference. Engine replay
uses the frozen development fixture, not held-out FD001 data. Both use
current synthetic replay timestamps. A replay may yield fewer events than
requested if its source has too few valid windows.

### PostgreSQL option

Use Docker Desktop Linux mode. Store a randomly generated local password in
an ignored file, retaining it for subsequent starts of the same volume.

```powershell
if (-not (Test-Path .env.stage6)) {
  "SENTINELX_DB_PASSWORD=$([guid]::NewGuid().ToString('N'))" | Set-Content .env.stage6
}
$env:SENTINELX_DB_PASSWORD = (Get-Content .env.stage6 -Raw).Trim().Split('=',2)[1]
docker compose --env-file .env.stage6 -f compose.monitoring.yml up -d --wait
$env:SENTINELX_DATABASE_URL = "postgresql://sentinelx:$($env:SENTINELX_DB_PASSWORD)@127.0.0.1:55432/sentinelx"
.\.venv-v2\Scripts\python.exe -m src.v2.app.smoke
```

Launch the same uvicorn command from that terminal. Do not commit the ignored
.env file or paste the connection URL. To stop PostgreSQL without deleting its
data, use `docker compose --env-file .env.stage6 -f compose.monitoring.yml stop`.
SQLite and PostgreSQL hold separate histories; no migration is performed.

### Optional online assistant

Set `SENTINELX_ALLOW_ONLINE=1` in the server process environment, in addition
to the existing valid Gemini key and model environment variables. The UI
then offers a per-question online checkbox. Without this opt-in it remains
offline. No key is needed for the offline workflow.

## Verification status

In the patch preparation environment, all 10 contract tests passed using
Python 3.12, FastAPI 0.141.1, Pydantic 2.13.4 and HTTPX 0.28.1. The JavaScript
passed Node syntax checking. All frozen aircraft and battery model file
hashes matched the original manifests in the provided archive. Contract
tests intentionally substitute predictors and do not measure real model quality.

Pending local Windows verification: dependency resolution in the existing
venv, real-model smoke (including the legacy bridge and CALCE workbook),
PostgreSQL execution and browser interaction. Full Stage 1–6 regression
suite remains to be run locally. No new accuracy, latency or cloud deployment
claims are made.

## Limitations

This is a single-worker local application; no authentication, TLS, retention
policy, pooling, remote deployment, streaming ingestion, or multi-worker
coordination. Bind to loopback only. Do not use with confidential operational
telemetry. The battery model represents a narrow laboratory protocol; the
engine predictor represents FD001 simulations. The chart is calculated from
recorded predictions; it is not an independent measurement. Diagnostic
categories are illustrative and not a certified fault detector or maintenance
decision. State resets on process restart and domain-specific storage failure.

## Windows integration verification and usability correction

The initial Windows smoke test passed with PostgreSQL, all three runtime
readiness flags true, six engine observations (cycles 206–211, final estimate
54.1044 cycles, WATCH), one battery observation (cycle 1, 104.1058% nominal
SOH, UNKNOWN pending persistence), and a cited offline assistant answer.
All ten initial application tests passed. The browser displayed the engine
trend, battery result, event history and Swagger API. SQLite was initially
selected in the browser server's environment; the user subsequently confirmed
PostgreSQL displayed after restarting with the configured database URL.

Follow-up changes:
- Reuse the original chronological CALCE reconciliation parser with an opt-in
  raw early-window field. A separate ignored replay cache contains only
  cycle indices and observed time/voltage/current, no capacity labels. The
  latest contiguous eligible block is selected by cycle index, not by error
  or measured SOH. A shorter genuine block may be returned if necessary.
  No decline is fabricated; adjacent observed estimates may fluctuate.
- Prepare the replay cache once with
  `python -m src.v2.app.battery_replay` before launching the dashboard.
  The full archive can take several minutes to parse on first use. The
  optional parser extension changes the existing training cache fingerprint,
  so a future training run may rebuild that cache; no retraining is needed
  for the application. The raw archive and model files are unchanged.
- Context-bound retrieval filters evidence to the selected event's domain;
  general questions without an event retain unrestricted project retrieval.
  Battery-specific UNKNOWN evidence now explains freshness and persistence.
  When the selected event changes, the UI clears the old answer and ignores
  late responses. The source event is displayed with asset and cycle.
- The original 18-question retrieval smoke remains 14/15 top-1 and 3/3
  out-of-scope abstentions in the patch environment; latency was not compared
  to the Windows benchmark. Five additional regression tests cover the
  replay cache, gap handling, domain isolation and diagnostic persistence.

Verification of the follow-up: 35 passing unit/contract tests and one
skipped ONNX roundtrip (missing training runtime in patch environment),
plus JS syntax checking. Real multi-cycle replay and the full Windows suite
remain pending. No new model performance claims.

### Final owner verification (following replay refinement)

The Windows replay preparation produced 880 accepted label-free windows
from CS2_35; the latest contiguous 12-cycle demo was 875–886. The full
legacy suite passed 14 tests (1 warning, 8.44 s) and the v2 suite passed
73 tests (9 warnings, 5 subtests, 58.86 s). The dashboard screenshots
showed PostgreSQL ready, engine RUL 52.07 cycles with WATCH, battery SOH
28.39% with CRITICAL, and battery-specific offline citation
`battery-unknown`. The selected-context caption appeared stale even
though the answer identified the correct event; a versioned script URL
is added during release preparation. These are development observations;
they do not constitute independent fault detection or accuracy evaluation.
