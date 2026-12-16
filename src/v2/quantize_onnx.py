"""INT8 dynamic and static QDQ quantization with graph and runtime profiling inspection."""

from __future__ import annotations

import json
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from src.v2.config import ARTIFACTS_DIR, REPO_ROOT, Stage1Config
from src.v2.data import load_fd001_training, load_split_manifest
from src.v2.features import Stage1Preprocessor


STAGE2_ARTIFACTS_DIR = REPO_ROOT / "models" / "v2" / "stage2"
CALIBRATION_SAMPLE_COUNT = 512
CALIBRATION_BATCH_SIZE = 64
CALIBRATION_SEED = 42


class TrainCalibrationDataReader(CalibrationDataReader):
    """Deterministic calibration reader strictly using training-engine samples."""

    def __init__(self, input_name: str, samples: np.ndarray, batch_size: int = 64) -> None:
        self.input_name = input_name
        self.batches = [
            {input_name: np.ascontiguousarray(samples[i : i + batch_size], dtype=np.float32)}
            for i in range(0, len(samples), batch_size)
        ]
        self._iter = iter(self.batches)

    def get_next(self) -> dict[str, np.ndarray] | None:
        return next(self._iter, None)

    def rewind(self) -> None:
        self._iter = iter(self.batches)


def inspect_onnx_graph(onnx_path: Path) -> dict[str, Any]:
    """Inspect graph node op types, initializer dtypes, and external data files."""
    model_meta = onnx.load(str(onnx_path), load_external_data=False)
    external_names: list[str] = []
    seen: set[str] = set()
    for init in model_meta.graph.initializer:
        if init.data_location == onnx.TensorProto.EXTERNAL:
            for entry in init.external_data:
                if entry.key == "location" and entry.value not in seen:
                    seen.add(entry.value)
                    external_names.append(entry.value)

    graph_bytes = onnx_path.stat().st_size
    ext_files: list[str] = []
    ext_bytes = 0
    for rel_name in external_names:
        ext_path = onnx_path.parent / rel_name
        if ext_path.exists():
            ext_files.append(str(ext_path.relative_to(REPO_ROOT)).replace("\\", "/"))
            ext_bytes += ext_path.stat().st_size

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    op_counts = Counter(node.op_type for node in model.graph.node)
    dtype_map = {
        tensor_type_val: name
        for name, tensor_type_val in onnx.TensorProto.DataType.items()
    }
    initializer_dtypes = Counter(
        dtype_map.get(init.data_type, str(init.data_type))
        for init in model.graph.initializer
    )

    quant_ops = {
        op: count
        for op, count in op_counts.items()
        if any(
            kw in op
            for kw in (
                "Quantize",
                "Dequantize",
                "MatMulInteger",
                "QLinear",
                "QGemm",
                "DynamicQuantize",
            )
        )
    }

    return {
        "graph_file_size_bytes": graph_bytes,
        "external_data_files": ext_files,
        "external_data_bytes": ext_bytes,
        "file_size_bytes": graph_bytes + ext_bytes,
        "node_count": len(model.graph.node),
        "op_counts": dict(op_counts),
        "quantized_graph_ops": quant_ops,
        "has_quantized_ops": len(quant_ops) > 0,
        "initializer_dtypes": dict(initializer_dtypes),
    }


def profile_cpu_execution(
    onnx_path: Path,
    sample_input: np.ndarray,
    threads: int = 4,
) -> dict[str, Any]:
    """Run one profiled CPUExecutionProvider pass and summarize executed kernel ops."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.enable_profiling = True
        opts.profile_file_prefix = str(Path(tmp_dir) / "ort_profile")

        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        input_name = session.get_inputs()[0].name
        output = session.run(None, {input_name: sample_input})[0]
        if not np.isfinite(output).all():
            raise ValueError(f"Non-finite output from {onnx_path.name}")

        prof_path = Path(session.end_profiling())
        events = json.loads(prof_path.read_text(encoding="utf-8"))

    node_events = [
        ev
        for ev in events
        if isinstance(ev, dict) and ev.get("cat") == "Node"
    ]
    executed_ops = Counter()
    providers_used = Counter()
    node_details = []
    for ev in node_events:
        args = ev.get("args", {})
        op_name = args.get("op_name", "unknown")
        provider = args.get("provider", "unknown")
        executed_ops[op_name] += 1
        providers_used[provider] += 1
        node_details.append(
            {
                "node_name": ev.get("name"),
                "op_name": op_name,
                "provider": provider,
                "dur_us": ev.get("dur"),
            }
        )

    return {
        "cpu_execution_succeeded": True,
        "executed_op_counts": dict(executed_ops),
        "providers_used": dict(providers_used),
        "executed_nodes": node_details,
    }


def quantize_stage2_models(
    stage1_dir: Path = ARTIFACTS_DIR,
    stage2_dir: Path = STAGE2_ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Perform dynamic INT8 and static QDQ INT8 quantization and inspect graphs."""
    cfg = Stage1Config()
    stage2_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = stage2_dir / "mlp_fp32.onnx"
    if not fp32_path.exists():
        raise FileNotFoundError(f"FP32 ONNX model not found: {fp32_path}")

    preprocessor = Stage1Preprocessor.load(stage1_dir / "preprocessing.joblib")
    manifest = load_split_manifest(stage1_dir / "split_manifest.json")

    # Prepare deterministic train-only calibration sample.
    df = load_fd001_training()
    train_units = set(manifest["train_units"])
    val_units = set(manifest["val_units"])
    assert train_units.isdisjoint(val_units)

    train_df = (
        df[df["unit"].isin(train_units)]
        .sort_values(["unit", "cycle"])
        .reset_index(drop=True)
    )
    rng = np.random.default_rng(CALIBRATION_SEED)
    sample_indices = np.sort(
        rng.choice(len(train_df), size=CALIBRATION_SAMPLE_COUNT, replace=False)
    )
    calib_df = train_df.iloc[sample_indices].reset_index(drop=True)
    X_calib = preprocessor.transform_tabular(calib_df)
    probe_batch = X_calib[:16]

    with tempfile.TemporaryDirectory() as tmp_dir:
        preproc_onnx_path = Path(tmp_dir) / "mlp_fp32_preproc.onnx"
        quant_pre_process(
            str(fp32_path),
            str(preproc_onnx_path),
            skip_symbolic_shape=False,
        )

        # 1. Dynamic INT8 quantization
        dynamic_path = stage2_dir / "mlp_int8_dynamic.onnx"
        dynamic_info: dict[str, Any] = {
            "method": "quantize_dynamic",
            "weight_type": "QuantType.QUInt8",
            "op_types_to_quantize": ["MatMul", "Gemm"],
        }
        try:
            quantize_dynamic(
                model_input=str(preproc_onnx_path),
                model_output=str(dynamic_path),
                weight_type=QuantType.QUInt8,
                op_types_to_quantize=["MatMul", "Gemm"],
            )
            dynamic_info["supported"] = True
            dynamic_info["graph_inspection"] = inspect_onnx_graph(dynamic_path)
            dynamic_info["runtime_profile"] = profile_cpu_execution(
                dynamic_path, probe_batch, threads=cfg.cpu_threads
            )
        except Exception as exc:
            dynamic_info["supported"] = False
            dynamic_info["error"] = f"{type(exc).__name__}: {exc}"

        # 2. Static QDQ INT8 quantization
        static_path = stage2_dir / "mlp_int8_static_qdq.onnx"
        static_info: dict[str, Any] = {
            "method": "quantize_static",
            "quant_format": "QuantFormat.QDQ",
            "calibrate_method": "CalibrationMethod.MinMax",
            "activation_type": "QuantType.QUInt8",
            "weight_type": "QuantType.QInt8",
            "op_types_to_quantize": ["MatMul", "Gemm"],
            "calibration": {
                "source": "train_FD001 train_units only",
                "train_engine_count": len(train_units),
                "sample_count": int(len(X_calib)),
                "batch_size": CALIBRATION_BATCH_SIZE,
                "seed": CALIBRATION_SEED,
                "official_test_used": False,
                "validation_set_used": False,
            },
        }
        try:
            reader = TrainCalibrationDataReader("input", X_calib, batch_size=CALIBRATION_BATCH_SIZE)
            quantize_static(
                model_input=str(preproc_onnx_path),
                model_output=str(static_path),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                calibrate_method=CalibrationMethod.MinMax,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                op_types_to_quantize=["MatMul", "Gemm"],
            )
            static_info["supported"] = True
            static_info["graph_inspection"] = inspect_onnx_graph(static_path)
            static_info["runtime_profile"] = profile_cpu_execution(
                static_path, probe_batch, threads=cfg.cpu_threads
            )
        except Exception as exc:
            static_info["supported"] = False
            static_info["error"] = f"{type(exc).__name__}: {exc}"

    fp32_inspection = inspect_onnx_graph(fp32_path)
    fp32_profile = profile_cpu_execution(fp32_path, probe_batch, threads=cfg.cpu_threads)

    quant_config = {
        "execution_provider": "CPUExecutionProvider",
        "fp32_baseline": {
            "path": str(fp32_path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "graph_inspection": fp32_inspection,
            "runtime_profile": fp32_profile,
        },
        "dynamic_int8": dynamic_info,
        "static_qdq_int8": static_info,
    }
    (stage2_dir / "quantization_config.json").write_text(
        json.dumps(quant_config, indent=2),
        encoding="utf-8",
    )
    return quant_config


if __name__ == "__main__":
    result = quantize_stage2_models()
    print("=== Stage 2 Quantization & Graph/Runtime Inspection ===")
    print(json.dumps(result, indent=2))
