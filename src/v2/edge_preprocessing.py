"""Portable NumPy-only edge preprocessor converted from frozen Stage 1 artifacts.

This module intentionally uses ONLY standard Python and NumPy (no pandas,
scikit-learn, PyTorch, or joblib) during edge preprocessing and inference.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from src.v2.config import ARTIFACTS_DIR, EXPECTED_COLUMNS, REPO_ROOT


STAGE3_ARTIFACTS_DIR = REPO_ROOT / "models" / "v2" / "stage3"


class EdgeValidationError(ValueError):
    """Raised when an input reading violates edge schema or finite-value rules."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export_edge_preprocessor_artifact(
    stage1_dir: Path = ARTIFACTS_DIR,
    stage3_dir: Path = STAGE3_ARTIFACTS_DIR,
) -> Path:
    """Convert frozen Stage 1 preprocessing artifacts to portable JSON without refitting.

    Uses `joblib` only at offline export time to inspect `preprocessing.joblib`
    and verify exact parity with `preprocessing_metadata.json`.
    """
    import joblib

    preproc_joblib_path = stage1_dir / "preprocessing.joblib"
    meta_json_path = stage1_dir / "preprocessing_metadata.json"

    preproc = joblib.load(preproc_joblib_path)
    meta = json.loads(meta_json_path.read_text(encoding="utf-8"))

    active_features = list(preproc.active_features_)
    dropped_features = list(preproc.dropped_features_)
    scaler_mean = [float(v) for v in preproc.scaler.mean_.tolist()]
    scaler_scale = [float(v) for v in preproc.scaler.scale_.tolist()]

    if active_features != list(meta["active_features"]):
        raise ValueError("Mismatch between preprocessing.joblib and preprocessing_metadata.json active_features.")
    if dropped_features != list(meta["dropped_features"]):
        raise ValueError("Mismatch between preprocessing.joblib and preprocessing_metadata.json dropped_features.")
    if not np.allclose(scaler_mean, meta["scaler_mean"], rtol=0.0, atol=1e-12):
        raise ValueError("Scaler mean mismatch against preprocessing_metadata.json.")
    if not np.allclose(scaler_scale, meta["scaler_scale"], rtol=0.0, atol=1e-12):
        raise ValueError("Scaler scale mismatch against preprocessing_metadata.json.")

    input_schema = {
        col: ("int64" if col in ("unit", "cycle") else "float32")
        for col in EXPECTED_COLUMNS
        if col != "unit"
    }

    payload: dict[str, Any] = {
        "schema_version": "sentinelx-edge-preproc-v1",
        "source_preprocessing_joblib": str(preproc_joblib_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "source_preprocessing_sha256": _sha256_file(preproc_joblib_path),
        "input_schema": input_schema,
        "candidate_features": list(preproc.candidate_features),
        "active_features": active_features,
        "active_feature_count": len(active_features),
        "dropped_features": dropped_features,
        "constant_feature_filter": {
            "method": "train_std_gt_threshold",
            "std_threshold": float(preproc.std_threshold),
            "feature_stds": {
                k: float(v) for k, v in preproc.feature_filter.feature_stds_.items()
            },
        },
        "scaler": {
            "type": "StandardScaler",
            "mean": scaler_mean,
            "scale": scaler_scale,
            "output_dtype": "float32",
        },
        "sequence_config": {
            "window_size": int(preproc.window_size),
            "padding_strategy": str(preproc.padding_strategy),
        },
        "validation_rules": {
            "require_all_active_features": True,
            "require_finite": True,
            "cycle_integer_ge_1": True,
        },
    }

    stage3_dir.mkdir(parents=True, exist_ok=True)
    out_path = stage3_dir / "edge_preprocessor.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


class NumpyEdgePreprocessor:
    """Pure Python + NumPy preprocessor replicating Stage1Preprocessor without pandas/sklearn."""

    def __init__(self, config: Mapping[str, Any]) -> None:
        self.config = dict(config)
        self.active_features: list[str] = list(config["active_features"])
        self.dropped_features: list[str] = list(config["dropped_features"])
        self.feature_count: int = len(self.active_features)
        self._feature_to_idx: dict[str, int] = {
            name: idx for idx, name in enumerate(self.active_features)
        }
        self._cycle_idx: int | None = self._feature_to_idx.get("cycle")
        self.mean = np.asarray(config["scaler"]["mean"], dtype=np.float64)
        self.scale = np.asarray(config["scaler"]["scale"], dtype=np.float64)

        if self.mean.shape != (self.feature_count,) or self.scale.shape != (self.feature_count,):
            raise ValueError("Scaler mean/scale shapes do not match active_features length.")
        if np.any(self.scale <= 0.0) or not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all():
            raise ValueError("Invalid non-finite or non-positive scaler parameters.")

        seq_cfg = config.get("sequence_config", {})
        self.window_size: int = int(seq_cfg.get("window_size", 30))
        self.padding_strategy: str = str(seq_cfg.get("padding_strategy", "left_edge_replicate"))

    @classmethod
    def from_json(cls, path: Path) -> "NumpyEdgePreprocessor":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(payload)

    def _extract_row(self, reading: Mapping[str, Any]) -> list[float]:
        row: list[float] = []
        for feat in self.active_features:
            if feat not in reading:
                raise EdgeValidationError(f"Missing required feature: '{feat}'")
            raw_val = reading[feat]
            if raw_val is None or isinstance(raw_val, bool):
                raise EdgeValidationError(f"Invalid non-numeric value for '{feat}': {raw_val!r}")
            try:
                val = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise EdgeValidationError(f"Non-numeric value for '{feat}': {raw_val!r}") from exc
            if not math.isfinite(val):
                raise EdgeValidationError(f"Non-finite value for '{feat}': {val!r}")
            if feat == "cycle":
                if val < 1.0 or not val.is_integer():
                    raise EdgeValidationError(f"Cycle must be an integer >= 1, got {raw_val!r}")
            row.append(val)
        return row

    def transform_one(self, reading: Mapping[str, Any]) -> np.ndarray:
        """Validate and standardize a single reading into shape (1, F) float32."""
        row = self._extract_row(reading)
        arr = np.asarray([row], dtype=np.float64)
        scaled = (arr - self.mean) / self.scale
        return np.ascontiguousarray(scaled, dtype=np.float32)

    def transform_batch(
        self,
        readings: Sequence[Mapping[str, Any]] | np.ndarray,
        feature_names: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Validate and standardize a batch of mappings or aligned 2D ndarray into (N, F) float32."""
        if isinstance(readings, np.ndarray):
            arr = np.asarray(readings, dtype=np.float64)
            if arr.ndim != 2:
                raise EdgeValidationError(f"Expected 2D array, got shape {arr.shape}.")
            if len(arr) == 0:
                raise EdgeValidationError("Input batch cannot be empty.")
            if feature_names is not None:
                name_to_col = {name: idx for idx, name in enumerate(feature_names)}
                missing = [f for f in self.active_features if f not in name_to_col]
                if missing:
                    raise EdgeValidationError(f"Missing required features: {missing}")
                col_indices = [name_to_col[f] for f in self.active_features]
                arr = arr[:, col_indices]
            elif arr.shape[1] != self.feature_count:
                raise EdgeValidationError(
                    f"Expected {self.feature_count} columns, got {arr.shape[1]}."
                )
            if not np.isfinite(arr).all():
                raise EdgeValidationError("Non-finite values (NaN or Inf) detected in batch.")
            if self._cycle_idx is not None:
                cycles = arr[:, self._cycle_idx]
                if np.any(cycles < 1.0) or not np.all(np.equal(np.mod(cycles, 1.0), 0.0)):
                    raise EdgeValidationError("Cycle must be an integer >= 1.")
        else:
            if len(readings) == 0:
                raise EdgeValidationError("Input batch cannot be empty.")
            rows = [self._extract_row(item) for item in readings]
            arr = np.asarray(rows, dtype=np.float64)

        scaled = (arr - self.mean) / self.scale
        return np.ascontiguousarray(scaled, dtype=np.float32)


PREPROC_PARITY_ATOL = 1e-6
PREPROC_PARITY_RTOL = 1e-6
PRED_PARITY_ATOL = 1e-4
PRED_PARITY_RTOL = 1e-5


def verify_edge_parity(
    stage1_dir: Path = ARTIFACTS_DIR,
    stage2_dir: Path = REPO_ROOT / "models" / "v2" / "stage2",
    stage3_dir: Path = STAGE3_ARTIFACTS_DIR,
    reports_dir: Path = REPO_ROOT / "reports" / "v2" / "stage3",
) -> dict[str, Any]:
    """Verify preprocessing parity and ONNX prediction parity on Stage 1 validation rows."""
    from src.v2.data import load_fd001_training, load_split_manifest
    from src.v2.edge_runtime import EdgeOnnxRulPredictor
    from src.v2.features import Stage1Preprocessor
    from src.v2.runtime import OnnxRulPredictor

    edge_preproc_path = export_edge_preprocessor_artifact(stage1_dir, stage3_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_split_manifest(stage1_dir / "split_manifest.json")
    val_units = set(manifest["val_units"])
    df = load_fd001_training()
    val_df = (
        df[df["unit"].isin(val_units)]
        .sort_values(["unit", "cycle"])
        .reset_index(drop=True)
    )
    records = val_df.to_dict(orient="records")

    stage1_preproc = Stage1Preprocessor.load(stage1_dir / "preprocessing.joblib")
    edge_preproc = NumpyEdgePreprocessor.from_json(edge_preproc_path)

    x_stage1 = stage1_preproc.transform_tabular(val_df)
    x_edge_batch = edge_preproc.transform_batch(records)
    x_edge_single = np.vstack([edge_preproc.transform_one(rec) for rec in records[:64]])

    preproc_diff_batch = np.abs(x_stage1 - x_edge_batch)
    preproc_diff_single = np.abs(x_stage1[:64] - x_edge_single)

    np.testing.assert_allclose(
        x_edge_batch, x_stage1, rtol=PREPROC_PARITY_RTOL, atol=PREPROC_PARITY_ATOL
    )
    np.testing.assert_allclose(
        x_edge_single, x_stage1[:64], rtol=PREPROC_PARITY_RTOL, atol=PREPROC_PARITY_ATOL
    )

    # Prediction parity: Stage 2 OnnxRulPredictor vs Stage 3 EdgeOnnxRulPredictor
    selection = json.loads((stage2_dir / "selection_manifest.json").read_text(encoding="utf-8"))
    selected_onnx_path = REPO_ROOT / selection["selected_onnx_path"]

    stage2_rt = OnnxRulPredictor(
        onnx_path=selected_onnx_path,
        preprocessing_path=stage1_dir / "preprocessing.joblib",
        model_format=selection["selected_runtime"],
    )
    edge_rt = EdgeOnnxRulPredictor(
        onnx_path=selected_onnx_path,
        edge_preprocessor_path=edge_preproc_path,
        model_format=f"{selection['selected_runtime']}_edge",
    )

    s2_res = stage2_rt.predict_batch(val_df)
    edge_res = edge_rt.predict_batch(records)
    s2_raw = np.asarray(s2_res.raw_predictions_cycles, dtype=np.float32)
    edge_raw = np.asarray(edge_res.raw_predictions_cycles, dtype=np.float32)
    s2_clip = np.asarray(s2_res.predictions_rul_cycles, dtype=np.float32)
    edge_clip = np.asarray(edge_res.predictions_rul_cycles, dtype=np.float32)

    np.testing.assert_allclose(edge_raw, s2_raw, rtol=PRED_PARITY_RTOL, atol=PRED_PARITY_ATOL)
    np.testing.assert_allclose(edge_clip, s2_clip, rtol=PRED_PARITY_RTOL, atol=PRED_PARITY_ATOL)

    # Single-reading parity check on 64 rows
    edge_single_preds = np.array(
        [edge_rt.predict_one(rec).predicted_rul_cycles for rec in records[:64]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(
        edge_single_preds, s2_clip[:64], rtol=PRED_PARITY_RTOL, atol=PRED_PARITY_ATOL
    )

    report = {
        "edge_preprocessor_path": str(edge_preproc_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "edge_preprocessor_bytes": edge_preproc_path.stat().st_size,
        "source_joblib_bytes": (stage1_dir / "preprocessing.joblib").stat().st_size,
        "validation_rows_checked": int(len(val_df)),
        "preprocessing_parity": {
            "atol": PREPROC_PARITY_ATOL,
            "rtol": PREPROC_PARITY_RTOL,
            "batch_max_abs_diff": float(preproc_diff_batch.max()),
            "batch_mean_abs_diff": float(preproc_diff_batch.mean()),
            "single64_max_abs_diff": float(preproc_diff_single.max()),
            "passed": True,
        },
        "onnx_prediction_parity": {
            "atol": PRED_PARITY_ATOL,
            "rtol": PRED_PARITY_RTOL,
            "raw_max_abs_diff": float(np.abs(s2_raw - edge_raw).max()),
            "raw_mean_abs_diff": float(np.abs(s2_raw - edge_raw).mean()),
            "clipped_max_abs_diff": float(np.abs(s2_clip - edge_clip).max()),
            "single64_max_abs_diff": float(np.abs(s2_clip[:64] - edge_single_preds).max()),
            "passed": True,
        },
    }
    (reports_dir / "edge_preprocessing_parity.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    summary = verify_edge_parity()
    print("=== Stage 3 Edge Preprocessing & ONNX Parity Report ===")
    print(json.dumps(summary, indent=2))
