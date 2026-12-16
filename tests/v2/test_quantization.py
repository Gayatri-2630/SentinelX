"""Unit and integration tests for ONNX INT8 quantization and calibration isolation."""

from __future__ import annotations

import json
import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnxruntime.quantization import (
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_dynamic,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch

from src.v2.config import ARTIFACTS_DIR, REPO_ROOT
from src.v2.data import load_split_manifest
from src.v2.models import MLPRegressor
from src.v2.quantize_onnx import TrainCalibrationDataReader, inspect_onnx_graph


STAGE2_DIR = REPO_ROOT / "models" / "v2" / "stage2"


def test_unit_synthetic_dynamic_and_static_qdq_quantization(tmp_path):
    """Unit test: quantize a synthetic ONNX MLP, inspect nodes, and run CPU inference."""
    torch.manual_seed(13)
    model = MLPRegressor(input_dim=6, hidden_dims=(16, 8), dropout=0.0)
    model.eval()

    fp32_path = tmp_path / "syn_fp32.onnx"
    preproc_path = tmp_path / "syn_preproc.onnx"
    dyn_path = tmp_path / "syn_dyn.onnx"
    qdq_path = tmp_path / "syn_qdq.onnx"

    dummy = torch.randn(1, 6, dtype=torch.float32)
    batch_dim = torch.export.Dim("batch_size", min=1)
    torch.onnx.export(
        model,
        (dummy,),
        str(fp32_path),
        input_names=["input"],
        output_names=["rul_pred"],
        dynamic_shapes={"x": {0: batch_dim}},
        opset_version=18,
        dynamo=True,
    )
    quant_pre_process(str(fp32_path), str(preproc_path), skip_symbolic_shape=False)

    quantize_dynamic(
        model_input=str(preproc_path),
        model_output=str(dyn_path),
        weight_type=QuantType.QUInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    dyn_info = inspect_onnx_graph(dyn_path)
    assert dyn_info["has_quantized_ops"] is True

    calib = np.random.default_rng(42).normal(size=(64, 6)).astype(np.float32)
    reader = TrainCalibrationDataReader("input", calib, batch_size=16)
    quantize_static(
        model_input=str(preproc_path),
        model_output=str(qdq_path),
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        calibrate_method=CalibrationMethod.MinMax,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=["MatMul", "Gemm"],
    )
    qdq_info = inspect_onnx_graph(qdq_path)
    assert qdq_info["has_quantized_ops"] is True

    for q_path in (dyn_path, qdq_path):
        sess = ort.InferenceSession(str(q_path), providers=["CPUExecutionProvider"])
        out = sess.run(None, {sess.get_inputs()[0].name: calib[:5]})[0]
        assert out.shape == (5, 1)
        assert np.isfinite(out).all()


def test_saved_stage2_quantized_models_and_train_only_calibration():
    """Artifact check: verify Stage 2 quantized artifacts, graph ops, and split preservation."""
    quant_cfg_path = STAGE2_DIR / "quantization_config.json"
    if not quant_cfg_path.exists():
        pytest.skip("Stage 2 quantization artifacts not generated yet.")

    quant_cfg = json.loads(quant_cfg_path.read_text(encoding="utf-8"))
    manifest = load_split_manifest(ARTIFACTS_DIR / "split_manifest.json")

    # Verify calibration strictly avoided validation and official test sets.
    calib_meta = quant_cfg["static_qdq_int8"]["calibration"]
    assert calib_meta["official_test_used"] is False
    assert calib_meta["validation_set_used"] is False
    assert calib_meta["train_engine_count"] == manifest["train_engine_count"]

    n_features = len(
        json.loads((ARTIFACTS_DIR / "mlp" / "features.json").read_text(encoding="utf-8"))[
            "features"
        ]
    )
    x_probe = np.zeros((3, n_features), dtype=np.float32)

    for key, filename in [
        ("dynamic_int8", "mlp_int8_dynamic.onnx"),
        ("static_qdq_int8", "mlp_int8_static_qdq.onnx"),
    ]:
        if quant_cfg[key]["supported"]:
            path = STAGE2_DIR / filename
            assert path.exists()
            model = onnx.load(str(path))
            onnx.checker.check_model(model)
            info = inspect_onnx_graph(path)
            assert info["has_quantized_ops"] is True

            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            out = sess.run(None, {sess.get_inputs()[0].name: x_probe})[0]
            assert out.shape == (3, 1)
            assert np.isfinite(out).all()
