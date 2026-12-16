"""Reusable offline ONNX Runtime predictor for SentinelX 2.0."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import onnxruntime as ort
import pandas as pd

from src.v2.features import Stage1Preprocessor


class RuntimeValidationError(ValueError):
    """Raised when input telemetry fails schema, cycle, or finite-value checks."""


class RuntimeInferenceError(RuntimeError):
    """Raised when ONNX Runtime session initialization or inference fails."""


@dataclass(frozen=True)
class InferenceResult:
    """Structured single-reading ONNX inference result."""

    predicted_rul_cycles: float
    raw_prediction_cycles: float
    latency_ms: float
    model_format: str
    execution_provider: str
    intra_op_num_threads: int
    inter_op_num_threads: int
    feature_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BatchInferenceResult:
    """Structured batch ONNX inference result."""

    predictions_rul_cycles: list[float]
    raw_predictions_cycles: list[float]
    batch_size: int
    latency_ms: float
    model_format: str
    execution_provider: str
    intra_op_num_threads: int
    inter_op_num_threads: int
    feature_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _postprocess_rul(raw: np.ndarray, clip_negative: bool = True) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    if clip_negative:
        return np.clip(arr, 0.0, None)
    return arr


class OnnxRulPredictor:
    """
    Offline CPU ONNX Runtime predictor using saved Stage 1 preprocessing.

    Note: Unpickling Stage1Preprocessor (`preprocessing.joblib`) requires
    `joblib`, `numpy`, `pandas`, and `scikit-learn` (no PyTorch or LightGBM).
    """

    def __init__(
        self,
        onnx_path: Path,
        preprocessing_path: Path,
        features_path: Path | None = None,
        model_format: str = "onnx",
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
        clip_negative_rul: bool = True,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.preprocessing_path = Path(preprocessing_path)
        self.model_format = model_format
        self.intra_op_num_threads = int(intra_op_num_threads)
        self.inter_op_num_threads = int(inter_op_num_threads)
        self.clip_negative_rul = bool(clip_negative_rul)

        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")
        if not self.preprocessing_path.exists():
            raise FileNotFoundError(
                f"Preprocessing artifact not found: {self.preprocessing_path}"
            )
        if self.intra_op_num_threads < 1 or self.inter_op_num_threads < 1:
            raise ValueError("Thread counts must be >= 1.")

        self.preprocessor = Stage1Preprocessor.load(self.preprocessing_path)
        self.features = list(self.preprocessor.active_features_)

        if features_path is not None:
            features_payload = json.loads(
                Path(features_path).read_text(encoding="utf-8")
            )
            if list(features_payload["features"]) != self.features:
                raise RuntimeValidationError(
                    "Saved features.json does not match preprocessor active_features_."
                )

        try:
            sess_options = ort.SessionOptions()
            sess_options.intra_op_num_threads = self.intra_op_num_threads
            sess_options.inter_op_num_threads = self.inter_op_num_threads
            self.session = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=sess_options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise RuntimeInferenceError(
                f"Failed to initialize ONNX Runtime session for {self.onnx_path}: {exc}"
            ) from exc

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.execution_provider = self.session.get_providers()[0]

    def _validate_and_prepare_dataframe(
        self,
        readings: pd.DataFrame | Sequence[Mapping[str, Any]],
    ) -> np.ndarray:
        if isinstance(readings, pd.DataFrame):
            df = readings
        else:
            if len(readings) == 0:
                raise RuntimeValidationError("Input batch cannot be empty.")
            df = pd.DataFrame(list(readings))

        if df.empty:
            raise RuntimeValidationError("Input DataFrame cannot be empty.")

        missing = [col for col in self.features if col not in df.columns]
        if missing:
            raise RuntimeValidationError(f"Missing required features: {missing}")

        try:
            numeric_matrix = df[self.features].to_numpy(dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise RuntimeValidationError(f"Non-numeric feature values provided: {exc}") from exc

        if not np.isfinite(numeric_matrix).all():
            raise RuntimeValidationError("Non-finite values (NaN or Inf) detected in input.")

        if "cycle" in df.columns:
            cycles = df["cycle"].to_numpy(dtype=np.float64)
            if (cycles < 1).any() or not np.all(np.equal(np.mod(cycles, 1), 0)):
                raise RuntimeValidationError("Cycle must be an integer >= 1.")

        try:
            scaled = self.preprocessor.transform_tabular(df)
        except Exception as exc:
            raise RuntimeValidationError(f"Preprocessing failed: {exc}") from exc
        return scaled

    def predict_scaled_array(self, scaled_array: np.ndarray) -> np.ndarray:
        """Run model-only inference on an already scaled (N, F) float32 array."""
        arr = np.asarray(scaled_array, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != len(self.features):
            raise RuntimeValidationError(
                f"Expected shape (N, {len(self.features)}), got {arr.shape}."
            )
        if not np.isfinite(arr).all():
            raise RuntimeValidationError("Non-finite values detected in scaled input array.")

        try:
            raw = self.session.run(
                [self.output_name],
                {self.input_name: np.ascontiguousarray(arr, dtype=np.float32)},
            )[0]
        except Exception as exc:
            raise RuntimeInferenceError(f"ONNX inference failed: {exc}") from exc

        if not np.isfinite(raw).all():
            raise RuntimeInferenceError("ONNX Runtime returned non-finite predictions.")
        return _postprocess_rul(raw, clip_negative=self.clip_negative_rul)

    def predict_one(self, reading: Mapping[str, Any]) -> InferenceResult:
        """Validate, preprocess, and predict RUL for a single sensor reading."""
        start_ns = time.perf_counter_ns()
        scaled = self._validate_and_prepare_dataframe([reading])
        try:
            raw = self.session.run([self.output_name], {self.input_name: scaled})[0]
        except Exception as exc:
            raise RuntimeInferenceError(f"ONNX inference failed: {exc}") from exc

        if not np.isfinite(raw).all():
            raise RuntimeInferenceError("ONNX Runtime returned non-finite prediction.")

        raw_val = float(np.asarray(raw, dtype=np.float32).reshape(-1)[0])
        pred_val = float(_postprocess_rul(raw, clip_negative=self.clip_negative_rul)[0])
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6

        return InferenceResult(
            predicted_rul_cycles=pred_val,
            raw_prediction_cycles=raw_val,
            latency_ms=elapsed_ms,
            model_format=self.model_format,
            execution_provider=self.execution_provider,
            intra_op_num_threads=self.intra_op_num_threads,
            inter_op_num_threads=self.inter_op_num_threads,
            feature_count=len(self.features),
        )

    def predict_batch(
        self,
        readings: pd.DataFrame | Sequence[Mapping[str, Any]],
    ) -> BatchInferenceResult:
        """Validate, preprocess, and predict RUL for a batch of readings."""
        start_ns = time.perf_counter_ns()
        scaled = self._validate_and_prepare_dataframe(readings)
        try:
            raw = self.session.run([self.output_name], {self.input_name: scaled})[0]
        except Exception as exc:
            raise RuntimeInferenceError(f"ONNX inference failed: {exc}") from exc

        if not np.isfinite(raw).all():
            raise RuntimeInferenceError("ONNX Runtime returned non-finite predictions.")

        raw_flat = np.asarray(raw, dtype=np.float32).reshape(-1)
        clipped_flat = _postprocess_rul(raw_flat, clip_negative=self.clip_negative_rul)
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6

        return BatchInferenceResult(
            predictions_rul_cycles=[float(v) for v in clipped_flat],
            raw_predictions_cycles=[float(v) for v in raw_flat],
            batch_size=int(len(scaled)),
            latency_ms=elapsed_ms,
            model_format=self.model_format,
            execution_provider=self.execution_provider,
            intra_op_num_threads=self.intra_op_num_threads,
            inter_op_num_threads=self.inter_op_num_threads,
            feature_count=len(self.features),
        )
