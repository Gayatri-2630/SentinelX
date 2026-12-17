# SentinelX 2.0 — Stage 2 Technical Report

**Scope:** ONNX Export, INT8 Quantization, Isolated Multi-Run Benchmarking, Frozen Model Selection, and Locked Official `FD001` Test Evaluation  
**Baseline Commit:** `c281f11` (`feature/sentinelx-2.0`)  
**Environment:** Windows (`Windows-11-10.0.26200-SP0`), Python `3.12.10` (`.venv-v2`), Intel Core i5-12450H (`12` logical CPUs), `16 GB` RAM, CPU-only (`torch==2.15.0+cpu`, `onnx==1.23.2`, `onnxruntime==1.32.0`, `onnxscript==0.7.2`, `psutil==7.2.2`)

---

## 1. ONNX Export & Numerical Parity

- **Frozen source artifacts (unmodified):** `models/v2/stage1/mlp/weights.pt` (`16,213` B, `3,329` trainable params), `models/v2/stage1/preprocessing.joblib` (`1,992` B), `models/v2/stage1/split_manifest.json` (`80` train / `20` validation engines).
- **Export (`src/v2/export_onnx.py`):** Exported `MLPRegressor` via PyTorch Dynamo ONNX exporter (`opset=18`) to `models/v2/stage2/mlp_fp32.onnx` (`8,147` B graph protobuf) alongside external weight data `models/v2/stage2/mlp_fp32.onnx.data` (`13,056` B, storing 3 external initializers: `net.0.weight`, `net.0.bias`, `net.3.weight`) for a total ONNX FP32 model artifact size of **`21,203` bytes** (dynamic batch axis `input: ["batch_size", 18] float32` → `rul_pred: ["batch_size", 1] float32`). **Both `mlp_fp32.onnx` and `mlp_fp32.onnx.data` are required together at inference time.**
- **Graph & provider check:** Passed `onnx.checker.check_model`; graph contains 5 static nodes (`Gemm × 3`, `Relu × 2`). Verified execution under `CPUExecutionProvider`.
- **Numerical parity (`atol = 1e-4`, `rtol = 1e-5`) across all `4,070` held-out validation rows:**
  - **Raw (pre-clip) max absolute difference:** `4.5776e-05` (`< 1e-4`, **PASSED**)
  - **Raw (pre-clip) mean absolute difference:** `6.0595e-06`
  - **Postprocessed (clipped `max(0.0, pred)`) max / mean abs diff:** `4.5776e-05` / `6.0595e-06`
  - **Dynamic batch sizes (`1`, `16`, `128`, `1024`):** All passed with `max_abs_diff <= 4.5776e-05`.
- **Exporter warning observed:** `torch.onnx.export` logged 4 `torchvision is not installed` registration warnings for unused vision ops (`nms`, `roi_align`, `roi_pool`, `deform_conv2d`). Non-fatal.

---

## 2. INT8 Quantization Experiments & Profiling Evidence

Quantization executed in `src/v2/quantize_onnx.py` after `quant_pre_process`, evaluated strictly on `CPUExecutionProvider`:

| Variant | Method & Config | Calibration Data | File Size (B) | Static Graph Ops & Initializer Dtypes | ORT CPU Profiled Executed Kernels |
|---|---|---|---:|---|---|
| **ONNX FP32** | Baseline (`mlp_fp32.onnx` + `mlp_fp32.onnx.data`) | None | 21,203 (8,147 + 13,056) | `Gemm: 3, Relu: 2` (`FLOAT: 6`, 3 external) | `FusedGemm: 2, Gemm: 1` (3 nodes) |
| **ONNX Dynamic INT8** | `quantize_dynamic`, `QuantType.QUInt8` weights on `MatMul`/`Gemm` | None | 9,691 (0 external) | `DynamicQuantizeLinear: 3, MatMulInteger: 3, Mul: 6, Cast: 3, Add: 3, Relu: 2` (`FLOAT: 6, UINT8: 6`) | `DynamicQuantizeMatMul: 3, Relu: 2, Add: 1` (6 nodes) |
| **ONNX Static QDQ INT8** | `quantize_static`, `QuantFormat.QDQ`, `MinMax`, `QUInt8` act / `QInt8` wt | `512` samples from **80 train engines only** (`seed=42`, batch `64`) | 13,712 (0 external) | `QuantizeLinear: 6, DequantizeLinear: 12, Gemm: 3, Relu: 2` (`UINT8: 6, INT8: 6, INT32: 6, FLOAT: 12`) | `QuantizeLinear: 3, QGemm: 3, DequantizeLinear: 3` (9 nodes) |

**Key empirical findings:**
1. Both quantized models genuinely execute integer matrix operations on `CPUExecutionProvider` (`DynamicQuantizeMatMul` for dynamic INT8; `QGemm` for static QDQ INT8).
2. However, `Relu`/`Add` (dynamic) and `QuantizeLinear`/`DequantizeLinear` (static QDQ) remain around the integer kernels — **not all operations execute in INT8**.
3. Because ORT quantization inlines all quantized weights into a single `.onnx` protobuf (`0` external initializers), **`onnx_int8_dynamic` (`9,691` B) reduced ONNX model size by `54.29%` (`11,683` B bundle)** and **`onnx_int8_static_qdq` (`13,712` B) reduced ONNX model size by `35.33%` (`15,704` B bundle)** relative to `onnx_fp32` (`21,203` B model / `23,195` B bundle). Despite that disk reduction, quantization added kernel dispatch overhead on this `3,329`-parameter MLP compared to FP32's 3 fused kernels (`FusedGemm × 2, Gemm × 1`).

---

## 3. Preprocessing & Runtime Dependency Audit

- **Reusable runtime (`src/v2/runtime.py`):** `OnnxRulPredictor` caches `CPUExecutionProvider` sessions, validates schema/finite/`cycle >= 1`, supports single-row and batch inference, and requires **no `torch`, `lightgbm`, Gemini, PostgreSQL, or internet connectivity** (verified via isolated subprocess `sys.modules` assertions).
- **Preprocessing dependency finding:** Unpickling `models/v2/stage1/preprocessing.joblib` (`Stage1Preprocessor`) does **not** import `torch` or `lightgbm`, **but does require `scikit-learn`, `pandas`, `joblib`, and `numpy`** at runtime (because `Stage1Preprocessor` wraps `sklearn.preprocessing.StandardScaler` and `src/v2/features.py` uses `pandas`). Notice `models/v2/stage1/preprocessing_metadata.json` already persists raw JSON `scaler_mean`, `scaler_scale`, and `active_features`, enabling a future pure-NumPy preprocessor in Stage 5 containers if desired.

---

## 4. Isolated Multi-Run Benchmark Results (`4,070` Validation Rows)

- **Protocol:** `3` independent subprocess runs per `(runtime, mode)` via `src/v2/benchmark_worker.py` (each importing only its own runtime stack), pinned to `intra_op_num_threads=4`, `inter_op_num_threads=1`, `OMP/MKL/OPENBLAS/NUMEXPR_NUM_THREADS=4`.
- **Timing:** `10` init loads; `100` warm-up + `1,000` timed single-reading calls (`batch=1`); `20` warm-up + `200` timed mini-batch calls (`batch=128`); `5` warm-up + `30` timed full-validation calls (`batch=4,070`).
- **Memory (`psutil`):** Background RSS polling at **`2.0 ms`** interval (`baseline_rss_mb` before load, `total_process_rss_mb` steady, `incremental_rss_mb = total - baseline`, `sampled_peak_rss_mb` during load+inference). Transient sub-2 ms allocation spikes may be missed.

### A. Model-Only Inference (Pre-Validated Array Input)

| Runtime | Val MAE | Val RMSE | Init p50 (ms) | Single Min (ms) | Single p50 (ms) | Single p95 ± SD (ms) | Single p99 (ms) | Batch-128 (samples/s) | Baseline / Total / Incr. / Peak RSS (MB) | Bundle Size (B) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `lightgbm` | 23.0660 | 30.2975 | 4.310 | 0.4025 | 0.4649 | 0.7068 ± 0.0265 | 0.8915 | 90,228 | 134.5 / 139.0 / +4.4 / 139.0 | 723,628 |
| `pytorch_fp32` | 21.8514 | 28.2145 | 1.782 | 0.0410 | 0.0492 | 0.0917 ± 0.0294 | 0.2316 | 1,772,605 | 196.0 / 200.9 / +5.0 / 201.0 | 18,205 |
| **`onnx_fp32`** | **21.8514** | **28.2145** | 4.467 | **0.0158** | **0.0165** | **0.0240 ± 0.0008** | **0.0775** | **3,093,834** | **51.1 / 61.0 / +10.0 / 61.0** | **23,195** |
| `onnx_int8_dynamic` | 21.8628 | 28.2282 | 5.028 | 0.0213 | 0.0222 | 0.0337 ± 0.0052 | 0.1110 | 2,516,317 | 51.1 / 60.8 / +9.8 / 60.8 | 11,683 |
| `onnx_int8_static_qdq` | 21.8854 | 28.2495 | 5.357 | 0.0221 | 0.0263 | 0.0405 ± 0.0081 | 0.1050 | 2,297,446 | 51.2 / 61.3 / +10.1 / 61.3 | 15,704 |

### B. End-to-End Inference (Validation + `Stage1Preprocessor` + Inference + Clipping)

| Runtime | Single p50 ± SD (ms) | Single p95 ± SD (ms) | Batch-128 (samples/s) | Full-Val (samples/s) | Baseline / Total / Incr. / Peak RSS (MB) |
|---|---:|---:|---:|---:|---|
| `lightgbm` | 1.3993 ± 0.0396 | 2.2266 ± 0.0485 | 48,997 | 129,863 | 135.3 / 140.9 / +5.6 / 140.9 |
| `pytorch_fp32` | 1.6192 ± 0.7075 | 3.1538 ± 0.9001 | 76,381 | 1,373,983 | 283.3 / 292.5 / +9.2 / 292.5 |
| `onnx_fp32` | 1.5518 ± 0.0244 | 2.9128 ± 0.5012 | 67,874 | 1,002,727 | 148.4 / 163.2 / +14.8 / 163.4 |
| `onnx_int8_dynamic` | 1.6534 ± 0.1294 | 2.9384 ± 0.2819 | 67,137 | 959,196 | 148.5 / 162.6 / +14.0 / 163.4 |
| `onnx_int8_static_qdq` | 1.6292 ± 0.0369 | 3.1342 ± 0.2788 | 66,658 | 964,566 | 148.5 / 163.5 / +15.1 / 163.6 |

**Benchmark Takeaways:**
- In **model-only** execution, `onnx_fp32` is **3.0× faster (`p50`) / 3.8× faster (`p95`)** than `pytorch_fp32`, **28.2× faster (`p50`)** than `lightgbm`, and uses **`61.0 MB` total RSS** (vs. `201.0 MB` for PyTorch FP32 — saving **~140 MB** RAM).
- On disk, `onnx_fp32` (`8,147` B graph + `13,056` B external `.onnx.data` + `1,992` B preprocessing = `23,195` B) is `27.4%` larger than `pytorch_fp32` (`18,205` B), whereas `onnx_int8_dynamic` (`11,683` B) and `onnx_int8_static_qdq` (`15,704` B) inline weights and shrink total bundle size by `35.8%` and `13.7%` vs. PyTorch (`54.3%` and `35.3%` model size reduction vs. `onnx_fp32`).
- In **end-to-end single-row** inference, constructing a 1-row `pandas.DataFrame` + `StandardScaler` accounts for **~99% of latency** (`~1.55 ms` vs. `0.0165 ms`) and adds **~97 MB** baseline RSS (`51 MB -> 148 MB`).
- Accuracy changes from quantization were small (`+0.0114` MAE / `+0.052%` for dynamic INT8; `+0.0339` MAE / `+0.155%` for static QDQ), and **both INT8 models were slower** than `onnx_fp32` due to quantization/dequantization dispatch overhead on small dense layers.

---

## 5. Frozen Model Selection & Locked Official `FD001` Test Evaluation

### Pre-Registered Selection Decision (`models/v2/stage2/selection_manifest.json`)
- **Unrounded PyTorch FP32 validation baselines:** `MAE = 21.85142995795688`, `RMSE = 28.214487357977912`.
- **Eligibility limits (`+0.50` MAE / `+0.75` RMSE):** `MAE <= 22.351430`, `RMSE <= 28.964487`.
- **Outcome:** All 3 ONNX candidates met accuracy eligibility; **`onnx_fp32`** won decisively on the prioritized criterion — single-reading `p95` latency (`0.0240 ms`, range `[0.0231, 0.0246] ms`, non-overlapping with dynamic INT8 `[0.0279, 0.0378] ms` and static QDQ `[0.0352, 0.0498] ms`) — with zero accuracy degradation and `23,195` B complete bundle size (`8,147` B graph + `13,056` B `.onnx.data` + `1,992` B preprocessing).
- **Frozen SHA-256 (`mlp_fp32.onnx`):** `f1fb735c760611cde713b291e61d3fd09ad0045aab7a90cf0b55e2c8307546fb`.
- **Frozen SHA-256 (`mlp_fp32.onnx.data`):** `c384b12ff7d62da50e6df3ef63c7cd9e01966a9ec0245fffeeba1ec151b2c3df`.

### Locked Official `FD001` Test Evaluation (`100` Engines, Final Observed Cycle Only)

| Model | Test Engines | Official Test MAE (cycles) | Official Test RMSE (cycles) |
|---|---:|---:|---:|
| **Selected Stage 2 (`onnx_fp32`)** | 100 | **20.5071** | **27.0095** |
| Reference Stage 1 `PyTorch MLP FP32` | 100 | 20.5071 | 27.0095 |
| Reference Stage 1 `LightGBM` (80 train engines) | 100 | 19.6276 | 26.7650 |

- Official test parity between `onnx_fp32` and `PyTorch MLP FP32`: `max_abs_diff = 3.0518e-05` cycles.
- As observed in Stage 1, `LightGBM` outperforms the single-step MLP on the truncated official final-cycle test (`19.63` vs `20.51` MAE) because LightGBM is stronger near late-life (`RUL 0–30`), whereas MLP was stronger overall across full validation trajectories (`21.85` vs `23.07` MAE). No post-test tuning was performed.

---

## 6. Automated Test Results

- **Legacy v1 tests (`.venv`):** `14 passed, 1 warning in 26.83s` (`tests/test_api.py`, `tests/test_anomaly_detector.py`; pre-existing `StarletteDeprecationWarning`).
- **Stage 1 + Stage 2 v2 tests (`.venv-v2`):** `20 passed in 30.60s` (`tests/v2/test_data_pipeline.py`, `tests/v2/test_sequences.py`, `tests/v2/test_models.py`, `tests/v2/test_onnx_export.py`, `tests/v2/test_quantization.py`, `tests/v2/test_runtime_and_benchmark.py`).

---

## 7. Known Limitations

- **INT8 on small MLPs:** Quantization shrinks serialized size (`54.3%` model reduction for dynamic INT8 via inlined weights) but offers no CPU latency benefit over fused `onnx_fp32` on a `3,329`-param MLP (`CPUExecutionProvider`).
- **External data coupling:** PyTorch's Dynamo ONNX exporter split `mlp_fp32.onnx` (`8,147` B) and `mlp_fp32.onnx.data` (`13,056` B); both files must be deployed and tracked together.
- **Integrity correction note:** An initial pass counted only `mlp_fp32.onnx` (`8,147` B / `10,139` B bundle) before including `mlp_fp32.onnx.data` (`13,056` B / `23,195` B bundle). All size metrics, hashes, and charts were updated transparently while keeping the frozen `onnx_fp32` selection (decisive `p95` winner) and official `FD001` test results unchanged.
- **End-to-end preprocessing overhead:** `OnnxRulPredictor` currently relies on `pandas` + `scikit-learn` (`Stage1Preprocessor`), adding `~1.5 ms` per single reading and `~97 MB` baseline RSS. Replacing `Stage1Preprocessor` with a pure-NumPy JSON scaler is recommended before Stage 5 container deployment.
- **Memory sampling granularity:** Peak RSS was polled at `2.0 ms`; sub-2 ms transient allocations may not be captured.
- **Hardware scope:** Measured on Windows `x86_64` laptop CPU only; no Linux container cgroup, embedded, or NPU measurements were performed.

---

## 8. Files Created & Modified

- **Dependencies:** `requirements-v2-stage2.txt`
- **Source (`src/v2/`):** `export_onnx.py`, `quantize_onnx.py`, `runtime.py`, `benchmark_worker.py`, `benchmark.py`, `select_and_test.py`
- **Artifacts (`models/v2/stage2/`):** `mlp_fp32.onnx`, `mlp_fp32.onnx.data`, `mlp_int8_dynamic.onnx`, `mlp_int8_static_qdq.onnx`, `quantization_config.json`, `selection_manifest.json`
- **Reports (`reports/v2/stage2/`):** `parity_report.json`, `benchmark_results.csv`, `benchmark_results.json`, `official_test_results.csv`, `official_test_summary.json`, `accuracy_comparison.png`, `latency_comparison.png`, `memory_and_size_comparison.png`, `STAGE2_REPORT.md`
- **Tests (`tests/v2/`):** `test_onnx_export.py`, `test_quantization.py`, `test_runtime_and_benchmark.py`
- **Modified:** None of Stage 1 or legacy files were altered (`Stage 1` artifacts, `src/api.py`, `Dockerfile`, `.venv`, and `README.backup.md` remain intact).

---

## 9. Exact Reproduction Commands

```powershell
# 1. Install Stage 2 dependencies into existing .venv-v2
.\.venv-v2\Scripts\python.exe -m pip install -r requirements-v2-stage2.txt

# 2. Export ONNX FP32 and verify parity
.\.venv-v2\Scripts\python.exe -m src.v2.export_onnx

# 3. Run dynamic & static QDQ INT8 quantization and profiling inspection
.\.venv-v2\Scripts\python.exe -m src.v2.quantize_onnx

# 4. Run multi-run isolated benchmarks and generate charts
.\.venv-v2\Scripts\python.exe -m src.v2.benchmark

# 5. Freeze selection manifest and run locked official FD001 test evaluation
.\.venv-v2\Scripts\python.exe -m src.v2.select_and_test

# 6. Run legacy tests (.venv) and all v2 tests (.venv-v2)
.\.venv\Scripts\python.exe -m pytest tests/test_api.py tests/test_anomaly_detector.py -v
.\.venv-v2\Scripts\python.exe -m pytest tests/v2 -v
```
