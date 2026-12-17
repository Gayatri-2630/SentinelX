# Stage 4B — CALCE battery health extension

**Status: completed and verified on the project owner's Windows laptop.**
The frozen models and measured results were committed as `c236250`.
No raw data is committed. No simulated battery benchmark is represented as
a real measurement.

Base commit: `4b22441` on feature/sentinelx-2.0. Stages 1–4A and legacy
files are preserved. The battery module is independent of the engine RUL
pipeline, and does not yet alter the existing APIs or Docker image.

## Data and experiment

Source: [CALCE Battery Group, University of Maryland](https://web.calce.umd.edu/batteries/data/).
The published CS2_35–38 experiments use the same nominal 1C discharge
protocol and nominal capacity of 1.1 Ah. Consult the [CALCE citation
guidance](https://calce.umd.edu/battery-data) before redistribution or
publication. Raw archives are downloaded to ignored data/calce_cs2 and
source URLs and file hashes are recorded upon actual parsing.

- Train: CS2_35 and CS2_36.
- Validation and model selection: CS2_37.
- Held-out evaluation: CS2_38 (read only after artifacts and selection
  manifest are written).
- Target: per-discharge capacity increment / nominal 1.1 Ah × 100. Real
  Arbin export counters accumulate across cycles. Calculate the increment
  from the last non-discharge reading immediately before discharge to the
  final discharge reading. If the preceding sample is unavailable, use the
  first discharge reading and flag the possible missing initial increment.
  Reject nonmonotonic or inconsistent resets; report baseline counts and
  capacity range. These capacity fields are labels/metadata, not predictors.
- Fixed observation window: first 600 s after discharge starts, requiring
  samples through at least 570 s with no gaps exceeding 120 s. Inference
  is intended at the end of the observation window. Only the prefix enters
  the features; no full-discharge duration, energy, or current-cycle capacity
  is a predictor. Cycle index is included and compared with a cycle-only
  model.
- Training: linear regression baseline, LightGBM regression, 32/16-unit
  PyTorch MLP; training-only StandardScaler; validation early stopping.
- Selection: lowest validation MAE; ONNX MLP is a distinct portable candidate
  even when it is not the accuracy winner. Report all held-out models without
  post-test reselection.
- Regression metrics in SOH percentage points; report per-cell and SOH-band
  errors. One fixed test cell is a limited estimate of generalization.
- Temperature availability is recorded, not imputed or used as a predictor.

The parser expects Arbin XLSX workbooks with recognized headers and
chronological Date_Time values. It reads archives without extracting paths,
merges cycle groups by measured timestamp across dated workbooks, deduplicates exact copies and verified earlier row-sequence snapshots, and validates discharge completeness and protocol. Conflicting same-start groups are rejected.
Incomplete, sparse or malformed cycles are excluded with counts. Rejected
cycle groups remain in the global cycle-group index. It fails explicitly on
ambiguous chronology rather than guessing the order. Partial cycles across
workbooks are not silently stitched. The real files were parsed for all four cells. Do not tune preprocessing based on the held-out results.

A completed-discharge target is necessary for supervised evaluation. This
restricts the evaluated population: short, incomplete or altered-protocol
cycles may be excluded, particularly late in life. Report coverage alongside
errors; the model is not validated for arbitrary current profiles, pack
temperature variation, or actual fleets.

## Advisory diagnostic behavior

A per-cell state machine applies configurable-in-code illustrative SOH
boundaries (90/80/70 percent), two-cycle persistence and three percentage
points of recovery hysteresis. Missing or implausible evidence and cycle gaps
lead to UNKNOWN. These thresholds are illustrative health categories, not
certified safety limits or charging/vehicle control decisions. Historical
cycle replay is not a live telemetry/BMS integration.

## Reproduction (PowerShell, repository root)

```powershell
.\.venv-v2\Scripts\python.exe -m pip install -r requirements-v2-stage4b.txt
.\.venv-v2\Scripts\python.exe -m pytest tests/v2/test_stage4b_battery.py -v
.\.venv-v2\Scripts\python.exe -m src.v2.battery.train_eval train --download
.\.venv-v2\Scripts\python.exe -m src.v2.battery.train_eval evaluate --download
```

The download flag contacts CALCE for the four archives as needed. If the
downloads fail, manually place the official CS2_35.zip, CS2_36.zip,
CS2_37.zip and CS2_38.zip in data/calce_cs2/. Do not change provenance or
substitute synthetic data. Cached parsed rows are local and invalidated
against archive, parser and feature hashes. Training refuses to overwrite a
frozen selection; use evaluate after successful training, rather than
retraining to recover from a test download failure.

Generated evidence (only after successful execution):
- models/v2/stage4b: frozen models, ONNX/preprocessor and selection manifest.
- reports/v2/stage4b: split/data manifests, validation/test metrics, held-out
  curves, diagnostic replay, edge benchmark. The timing is CPU feature-matrix
  scaling + inference, not raw telemetry collection, container or ECU latency.

Legacy and v2 regression suites should be run locally after the new tests:
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_api.py tests/test_anomaly_detector.py -q
.\.venv-v2\Scripts\python.exe -m pytest tests/v2 -q
```

## Regression verification

On the project owner's Windows laptop (2026-12-17), the legacy test suite
reported 14 passed and one warning; the v2 suite reported 49 passed, eight
warnings and five subtests passed. This includes the 12 Stage 4B test cases.
The warnings involve legacy scikit-learn pickle versions, the legacy
TorchScript ONNX exporter, and the Starlette test client. They are recorded
rather than suppressed. The implementation environment separately ran 11
fixture tests with one optional ONNX test skipped because its training
dependencies were absent.

## Rejected development experiment (before holdout access)

An initial real-data development run incorrectly treated the cumulative
capacity counter as individual-cycle capacity. It accepted only 27/886,
34/976 and 35/1043 cycle groups on CS2_35, CS2_36 and CS2_37 respectively.
The resulting 35-row validation MLP MAE (10.19 percentage points) is not
representative and the run is rejected. Inspection of the training cell
showed increasing cumulative end-of-discharge readings (1.0416, 2.0859,
3.1330 Ah over the first three cycles of one export), with approximately
1.03 Ah measured increments. The corrected target and regression tests were
introduced before CS2_38 was downloaded/evaluated. The original development
artifacts and reports should be retained locally outside the corrected
output directories, under ignored data/. No held-out model selection uses
these rejected results.

## Final measured results

| Cell | Partition | Accepted / unique cycle groups | Exclusions (unique) |
|---|---|---:|---:|
| CS2_35 | Train | 880 / 886 | 6 |
| CS2_36 | Train | 948 / 976 | 28 |
| CS2_37 | Validation | 1036 / 1043 | 7 |
| CS2_38 | Test | 1025 / 1032 | 7 |

All accepted cycles used the preceding non-discharge capacity baseline.
Duplicate exports are counted separately from unique cycle groups. The three
development cells yielded 2,864 accepted groups out of 2,905 (98.6%);
the test cell yielded 1,025 out of 1,032 (99.3%). Temperature was unavailable.
There were 21 training groups with insufficient early-window coverage.

| Model | Validation MAE (pp) | Validation RMSE (pp) | Held-out MAE (pp) | Held-out RMSE (pp) |
|---|---:|---:|---:|---:|
| Cycle-index linear | 8.8045 | 10.1806 | 9.1414 | 10.6696 |
| LightGBM | 0.9206 | 1.2587 | 1.8316 | 3.0625 |
| PyTorch ONNX MLP | 1.2520 | 1.6971 | 1.8028 | 2.6855 |

LightGBM remains the validation-selected accuracy model. The MLP remains
the predesignated edge model and happened to outperform LightGBM on this
one held-out cell; no post-test reselection or retraining was performed.
The MLP reduces held-out MAE by 80.3% relative to the cycle-index baseline.
The MLP has 961 trainable parameters, and the maximum
validation PyTorch/ONNX difference was 7.63e-06 pp.
The model and NumPy preprocessing bundle totals 5,494 bytes.
Local CPU benchmark: p50 0.0284 ms, p95 0.0544 ms,
p99 0.0650 ms, 30,187 rows/s, measured over
1000 single-row repetitions after 50 warm-ups.
This excludes telemetry acquisition and early-window feature extraction;
the battery pipeline is not validated in the Stage 4A Linux container.

Evidence: [validation metrics](validation_metrics.json), [held-out metrics](test_metrics.json),
[dataset manifest](dataset_manifest.json), [benchmark](edge_benchmark.json),
[observed vs predicted plot](heldout_soh.png), [diagnostic replay](diagnostic_replay.json).

## Limitations and next step

Four closely related laboratory cells, one held-out cell and one discharge
protocol cannot establish performance on arbitrary EV packs. The stage
estimates capacity-based SOH after 600 seconds of discharge, not battery
RUL, safety status, or real-time control. The low-SOH band has higher
error than the middle band. No cell fault labels or safety certification
are provided. Battery telemetry outside the validated domain requires
further evaluation. The next stage adds a read-only diagnostic assistant.
