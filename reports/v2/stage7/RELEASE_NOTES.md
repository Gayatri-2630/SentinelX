# SentinelX 2.0.0 — proposed release notes

**Scope:** Portfolio/research release extending the original predictive-maintenance API into a CPU-oriented, multi-domain monitoring prototype. The original API and its artifacts remain available.

## Highlights

- Asset-level splits and comparable LightGBM, MLP and causal CNN engine training.
- FP32 ONNX export and parity checks, dynamic/static INT8 experiments, independent CPU benchmarks and locked official FD001 evaluation.
- NumPy preprocessing, causal telemetry buffer, deterministic diagnostic states and replay with a legacy Isolation Forest subprocess.
- Offline Linux engine inference with resource limits, checksum checks, non-root execution and measured performance.
- CALCE battery SOH estimation using early-discharge features, corrected cumulative capacity labels, cell-level holdout evaluation and a portable ONNX predictor.
- Curated diagnostic retrieval with citations, optional Gemini evidence selection and deterministic offline fallback.
- Local FastAPI monitoring dashboard, event history in SQLite or PostgreSQL, real development replay and domain-aware assistant.
- Documented benchmark scope, reproducible setup and CI workflow.

## Verified before release preparation (owner's Windows laptop)

- 14 legacy tests and 73 v2 tests passed (87 tests total), with existing Starlette, scikit-learn compatibility and ONNX exporter warnings.
- PostgreSQL real-model smoke passed: engine, battery and legacy anomaly model ready; event persistence and cited offline answer verified.
- After replay refinement, the CALCE training archive prepared 880 label-free early windows. The browser displayed cycles 875–886, final SOH estimate 28.39%, CRITICAL; engine cycles 206–217 ended at 52.07 cycles, WATCH. These are development replay outputs and illustrative states, not independent accuracy or fault confirmation.
- The battery-specific citation was observed in the updated dashboard. The browser context label appeared stale in one screenshot; the script URL now has a release version query parameter to encourage a fresh browser load. Confirmation after refresh is pending.

## Changes in release preparation

- Root README now describes the complete v2 system with a Mermaid architecture diagram, measured comparisons, installation, API and reproduction instructions. Original README and project status are archived at the repository root.
- GitHub Actions checks legacy tests on Linux, dataset-free v2 tests on Windows and a separate Linux edge image verify run. Two live Docker integration tests are separately omitted from the v2 hosted suite; raw-data tests skip without raw assets. The full local regression includes both. Legacy scikit-learn is explicitly matched to the original pickle version.
- No trained models were changed. No hosted deployment was created.

## Outstanding release gates

The hosted workflow has not run in the patch preparation environment. Verify all jobs on GitHub before merging. The updated real-model smoke result and browser cache refresh should also be checked locally. No claim of a passing hosted CI run, certified diagnosis, real EV validation, or production deployment is made.
