"""Lightweight ONNX edge RUL runtime using only NumPy and ONNX Runtime."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import onnxruntime as ort

from src.v2.edge_preprocessing import EdgeValidationError, NumpyEdgePreprocessor


class EdgeInferenceError(RuntimeError):
    """Raised when ONNX Runtime session setup or inference fails."""


@dataclass(frozen=True)
class EdgeInferenceResult:
    """Structured single-reading output from the lightweight NumPy + ONNX runtime."""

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
class EdgeBatchResult:
    """Structured batch output from the lightweight NumPy + ONNX runtime."""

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


def _postprocess(raw: np.ndarray, clip_negative: bool = True) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float32).reshape(-1)
    if clip_negative:
        return np.clip(arr, 0.0, None)
    return arr


class EdgeOnnxRulPredictor:
    """Lightweight offline ONNX Runtime predictor with zero pandas/sklearn/torch/joblib deps."""

    def __init__(
        self,
        onnx_path: Path,
        edge_preprocessor_path: Path,
        model_format: str = "onnx_fp32_edge",
        intra_op_num_threads: int = 4,
        inter_op_num_threads: int = 1,
        clip_negative_rul: bool = True,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.edge_preprocessor_path = Path(edge_preprocessor_path)
        self.model_format = model_format
        self.intra_op_num_threads = int(intra_op_num_threads)
        self.inter_op_num_threads = int(inter_op_num_threads)
        self.clip_negative_rul = bool(clip_negative_rul)

        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")
        if not self.edge_preprocessor_path.exists():
            raise FileNotFoundError(
                f"Edge preprocessor artifact not found: {self.edge_preprocessor_path}"
            )
        if self.intra_op_num_threads < 1 or self.inter_op_num_threads < 1:
            raise ValueError("Thread counts must be >= 1.")

        self.preprocessor = NumpyEdgePreprocessor.from_json(self.edge_preprocessor_path)
        self.features = list(self.preprocessor.active_features)

        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.intra_op_num_threads
            opts.inter_op_num_threads = self.inter_op_num_threads
            self.session = ort.InferenceSession(
                str(self.onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:
            raise EdgeInferenceError(
                f"Failed to load ONNX Runtime session for {self.onnx_path}: {exc}"
            ) from exc

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.execution_provider = self.session.get_providers()[0]

    def predict_one(self, reading: Mapping[str, Any]) -> EdgeInferenceResult:
        start_ns = time.perf_counter_ns()
        scaled = self.preprocessor.transform_one(reading)
        try:
            raw = self.session.run([self.output_name], {self.input_name: scaled})[0]
        except Exception as exc:
            raise EdgeInferenceError(f"ONNX inference failed: {exc}") from exc
        if not np.isfinite(raw).all():
            raise EdgeInferenceError("ONNX Runtime returned non-finite prediction.")

        raw_val = float(np.asarray(raw, dtype=np.float32).reshape(-1)[0])
        pred_val = float(_postprocess(raw, clip_negative=self.clip_negative_rul)[0])
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6

        return EdgeInferenceResult(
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
        readings: Sequence[Mapping[str, Any]] | np.ndarray,
        feature_names: Sequence[str] | None = None,
    ) -> EdgeBatchResult:
        start_ns = time.perf_counter_ns()
        scaled = self.preprocessor.transform_batch(readings, feature_names=feature_names)
        try:
            raw = self.session.run([self.output_name], {self.input_name: scaled})[0]
        except Exception as exc:
            raise EdgeInferenceError(f"ONNX inference failed: {exc}") from exc
        if not np.isfinite(raw).all():
            raise EdgeInferenceError("ONNX Runtime returned non-finite predictions.")

        raw_flat = np.asarray(raw, dtype=np.float32).reshape(-1)
        clipped_flat = _postprocess(raw_flat, clip_negative=self.clip_negative_rul)
        elapsed_ms = (time.perf_counter_ns() - start_ns) / 1e6

        return EdgeBatchResult(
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
