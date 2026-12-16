# SentinelX 2.0 — Stage 1 Technical Report

**Scope:** Reproducible FD001 ML Pipeline and CPU-Only PyTorch Model Development  
**Environment:** Windows, Python `3.12.10` (`.venv-v2`), Intel i5-12450H, 16 GB RAM, CPU-only (`torch==2.15.0+cpu`, `cuda.is_available() == False`)

---

## 1. Model Architectures

All three models consume the exact same dynamically derived training feature set (`F = 18` active features on FD001: `setting_1`, `setting_2`, 15 non-constant sensors, and `cycle`; 7 zero/near-zero-variance features dropped via `std > 1e-9` fit on training engines only). All models apply identical postprocessing: `clip_negative_rul(pred) = max(0.0, pred)`.

### A. LightGBM Baseline (`LGBMRegressor`)
- **Inputs:** Unscaled tabular observation `(B, F)`
- **Configuration:** `n_estimators=500`, `learning_rate=0.03`, `num_leaves=15`, `max_depth=5`, `min_child_samples=20`, `subsample=0.8`, `colsample_bytree=0.8`, `random_state=42`, `n_jobs=4`.
- **Output:** `(B,)` predicted RUL in cycles.

### B. Lightweight PyTorch MLP (`MLPRegressor`)
- **Trainable Parameters:** `3,329`
- **Architecture & Tensor Shapes:**
  - Input (standardized latest observation): `(B, F)`
  - `Linear(F, 64) → ReLU → Dropout(0.1)`: `(B, 64)`
  - `Linear(64, 32) → ReLU`: `(B, 32)`
  - `Linear(32, 1)`: `(B, 1)` → squeezed to `(B,)` in inference helper.

### C. Lightweight PyTorch Causal 1D-CNN (`CausalCNN1D`)
- **Trainable Parameters:** `5,409`
- **Architecture & Tensor Shapes (`T = 30`, `channels = 32`, `kernel_size = 3`, `head_dim = 16`):**
  - Input (standardized causal window): `(B, F, 30)`
  - `ConstantPad1d((2, 0), 0.0)` → `(B, F, 32)` → `Conv1d(F, 32, kernel_size=3, padding=0)` + `ReLU` → `(B, 32, 30)`
  - `ConstantPad1d((2, 0), 0.0)` → `(B, 32, 32)` → `Conv1d(32, 32, kernel_size=3, padding=0)` + `ReLU` → `(B, 32, 30)`
  - Pooling: `AdaptiveAvgPool1d(1)` → `(B, 32, 1)` → `Flatten(start_dim=1)` → `(B, 32)`
  - `Linear(32, 16) → ReLU` → `(B, 16)` → `Linear(16, 1)` → `(B, 1)` → squeezed to `(B,)`.

---

## 2. Training Methodology

- **Seeding & Determinism:** Global seeds fixed (`random_seed = 42`) across Python `random`, `numpy`, `torch.manual_seed`, `torch.use_deterministic_algorithms(True)`, and `DataLoader` generator. CPU thread count bounded via `torch.set_num_threads(4)`.
- **Preprocessing (Train-Only):** `ConstantFeatureFilter(std_threshold=1e-9)` and `StandardScaler` fit strictly on the 80 training engines and persisted to `models/v2/stage1/preprocessing.joblib` (`1,992` bytes).
- **Causal Sequence Construction:** Strictly per-engine causal windows `[max(1, t - 29) .. t]` of fixed length `30`. Early cycles (`t < 30`) are left-padded by replicating the engine's earliest cycle (`cycle = 1`, `left_edge_replicate`). No windows cross engine boundaries or read future observations.
- **Optimization & Checkpointing:** PyTorch models trained with `AdamW(lr=1e-3, weight_decay=1e-4)`, `MSELoss`, mini-batch size `128`, max `60` epochs, and early stopping (`patience=8`, `min_delta=1e-4`). Upon stopping, each model explicitly **restores its best validation checkpoint** (`best_epoch`) before saving weights and running evaluation.

---

## 3. Dataset Partitions (`FD001` Only)

- **Source:** `train_FD001.txt` (`100` engines, `20,631` rows). Official `test_FD001.txt` and `RUL_FD001.txt` were **never accessed**.
- **Engine-Level Split (`GroupShuffleSplit(test_size=0.2, random_state=42)`):**
  - **Training:** `80` engines, `16,561` rows, max cycle range `128–362` (mean `207.0`, std `47.5`).
  - **Validation:** `20` engines (`[1, 5, 11, 13, 19, 23, 31, 32, 34, 40, 45, 46, 54, 71, 74, 77, 78, 81, 84, 91]`), `4,070` rows, max cycle range `135–269` (mean `203.5`, std `42.6`).
  - Disjointness verified and persisted to `models/v2/stage1/split_manifest.json`.
- **Target:** Raw uncapped linear `RUL = max_cycles - cycle`.
- **Retained Features (`18`):** `setting_1`, `setting_2`, `sensor_2`, `sensor_3`, `sensor_4`, `sensor_6`, `sensor_7`, `sensor_8`, `sensor_9`, `sensor_11`, `sensor_12`, `sensor_13`, `sensor_14`, `sensor_15`, `sensor_17`, `sensor_20`, `sensor_21`, `cycle`.
- **Dropped Constant Features (`7`):** `setting_3`, `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19`.

---

## 4. Actual Validation Results

### Overall Held-Out Validation Comparison (`4,070` Identical Rows, `20` Engines)

| Model | MAE (cycles) | RMSE (cycles) | Train Time (s) | Parameters | Model Artifact | Preprocessing Artifact | Total Bundle | Best / Stopped Epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **LightGBM** | 23.0660 | 30.2975 | 0.2345 | N/A (500 trees) | 721,636 B | 1,992 B | 723,628 B | N/A |
| **PyTorch MLP** | **21.8514** | **28.2145** | 6.5053 | 3,329 | **16,213 B** | 1,992 B | **18,205 B** | 18 / 26 |
| **PyTorch 1D-CNN** | 24.2801 | 31.3442 | 8.9074 | 5,409 | 25,165 B | 1,992 B | 27,157 B | 7 / 15 |

*Loss curves:* Saved in `reports/v2/stage1/mlp_loss_curve.png` and `reports/v2/stage1/cnn1d_loss_curve.png`. Validation MSE sits below training MSE for both PyTorch models because the 80 training engines contain longer outlier trajectories (up to `362` cycles, where raw uncapped RUL variance and squared errors are large), whereas the 20 validation engines max out at `269` cycles.

### Fixed Fractional Lifetime Observation Points (`20` Engines per Point)

| Observation Point | Mean Actual RUL | LightGBM MAE / RMSE | PyTorch MLP MAE / RMSE | PyTorch 1D-CNN MAE / RMSE |
|---|---:|---:|---:|---:|
| **25%** | 152.55 | 30.76 / 37.44 | 28.41 / **32.64** | **27.94** / 34.37 |
| **50%** | 101.65 | 25.94 / 31.35 | **23.49** / **29.30** | 26.61 / 31.66 |
| **75%** | 50.95 | **14.97** / **18.88** | 16.94 / 19.77 | 19.92 / 23.67 |
| **90%** | 20.35 | **5.72** / **8.50** | 8.63 / 11.07 | 14.28 / 17.58 |
| **100% (Last Cycle Sanity Check, RUL=0)** | 0.00 | **3.90** / **4.37** | 11.11 / 12.66 | 17.59 / 19.56 |

### RUL Stage Breakdown (All `4,070` Validation Rows)

| RUL Band | Rows | LightGBM MAE / RMSE | PyTorch MLP MAE / RMSE | PyTorch 1D-CNN MAE / RMSE |
|---|---:|---:|---:|---:|
| **0–30** | 620 | **5.69** / **8.14** | 10.28 / 13.12 | 14.57 / 18.11 |
| **31–60** | 600 | **16.17** / **21.26** | 17.60 / 21.63 | 18.77 / 23.07 |
| **61–100** | 800 | 25.97 / 31.50 | **23.12** / **27.72** | 26.23 / 31.19 |
| **101+** | 2,050 | 29.21 / 35.82 | **26.10** / **33.04** | 28.07 / 36.27 |

### Investigation of `CausalCNN1D` Behavior
`CausalCNN1D` stopped early at epoch 7 and trailed both `MLPRegressor` and `LightGBM` in late life (`RUL 0–30` MAE `14.57`; `100%` sanity check MAE `17.59`). Inspecting the architecture explains why: `AdaptiveAvgPool1d(1)` averages all `30` timesteps `[t-29 .. t]` with equal `1/30` weight. Because true RUL decreases linearly with `t`, uniform global pooling across the past 30 cycles blurs the current cycle `t` and biases late-life predictions upward toward the ~15-cycle window average.

---

## 5. Selected Model for Stage 2 ONNX Conversion

- **Selected PyTorch Candidate:** **`PyTorch MLP` (`MLPRegressor`)**
- **Rationale:**
  1. Best overall validation accuracy (`MAE 21.85`, `RMSE 28.21` vs. LightGBM `23.07 / 30.30` and 1D-CNN `24.28 / 31.34`).
  2. Smallest model footprint (`16,213` bytes weights; `18,205` bytes total with preprocessing — ~40× smaller than LightGBM's `723,628` bytes).
  3. Standard dense `Linear + ReLU` graph converts directly to ONNX and INT8 dynamic/static quantization.
  4. LightGBM remains the stronger late-life (`RUL 0–30`) benchmark baseline and should be kept as the reference comparator during Stage 2 ONNX/INT8 benchmarking (and optionally exported alongside MLP if desired).

---

## 6. Known Limitations

- **FD001 only:** Trained and validated solely on single-condition, single-fault `FD001`; does not generalize to multi-regime (`FD002`/`FD004`) or dual-fault (`FD003`) subsets.
- **No official test evaluation yet:** `test_FD001.txt` remains strictly untouched until the locked Stage 2 benchmark after ONNX conversion and INT8 quantization.
- **`cycle` dependency & uncapped MSE objective:** Training with raw uncapped RUL and `MSELoss` places disproportionate weight on early-life cycles (`RUL 101+`), helping MLP overall while favoring LightGBM near failure (`RUL 0–30`).
- **1D-CNN pooling bias:** Uniform `AdaptiveAvgPool1d(1)` degrades end-of-life accuracy compared to single-step features; last-step or attention pooling was deferred to avoid excessive Stage 1 tuning.
- **Legacy v1 warning:** Original `.venv` test run emits one `StarletteDeprecationWarning` regarding `httpx` / `TestClient` (pre-existing, untouched).

---

## 7. Automated Test Results

- **Legacy v1 suite (`.venv`):** `14 passed, 1 warning in 7.36s` (`tests/test_api.py`, `tests/test_anomaly_detector.py`).
- **Stage 1 v2 suite (`.venv-v2`):** `11 passed in 11.55s` (`tests/v2/test_data_pipeline.py`, `tests/v2/test_sequences.py`, `tests/v2/test_models.py`), covering split isolation, dynamic constant-feature filtering, NaN/Inf/schema validation, feature ordering, causal windowing, `<30` left-edge padding, model shapes, conv causality, and deterministic save/load.

---

## 8. Files Created and Modified

- **Modified:** `.gitignore` (added `.venv-v2/`)
- **Created (Environment & Dependencies):** `requirements-v2-stage1.txt` (plus gitignored `.venv-v2/`)
- **Created (Code):** `src/__init__.py`, `src/v2/__init__.py`, `src/v2/config.py`, `src/v2/data.py`, `src/v2/features.py`, `src/v2/models.py`, `src/v2/train.py`, `src/v2/evaluate.py`
- **Created (Tests):** `tests/v2/__init__.py`, `tests/v2/test_data_pipeline.py`, `tests/v2/test_sequences.py`, `tests/v2/test_models.py`
- **Created (Artifacts under `models/v2/stage1/`):** `split_manifest.json`, `preprocessing.joblib`, `preprocessing_metadata.json`, `lightgbm/*`, `mlp/*`, `cnn1d/*`
- **Created (Reports under `reports/v2/stage1/`):** `validation_comparison.csv`, `lifecycle_fractions.csv`, `rul_stage_breakdown.csv`, `evaluation_summary.json`, `mlp_loss_curve.png`, `cnn1d_loss_curve.png`, `STAGE1_REPORT.md`

---

## 9. Exact Reproduction Commands

```powershell
# 1. Create isolated Python 3.12.10 virtual environment (from repository root)
C:\Users\Gayatri\AppData\Local\Programs\Python\Python312\python.exe -m venv .venv-v2

# 2. Install CPU-only PyTorch and pinned Stage 1 dependencies
.\.venv-v2\Scripts\python.exe -m pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
.\.venv-v2\Scripts\python.exe -m pip install -r requirements-v2-stage1.txt

# 3. Train Stage 1 models (LightGBM, PyTorch MLP, PyTorch Causal 1D-CNN)
.\.venv-v2\Scripts\python.exe -m src.v2.train

# 4. Run fair validation evaluation and generate plots/CSVs
.\.venv-v2\Scripts\python.exe -m src.v2.evaluate

# 5. Run original v1 tests in .venv and Stage 1 v2 tests in .venv-v2
.\.venv\Scripts\python.exe -m pytest tests/test_api.py tests/test_anomaly_detector.py -v
.\.venv-v2\Scripts\python.exe -m pytest tests/v2 -v
```
