"""Unit and integration tests for ONNX FP32 export and PyTorch numerical parity."""

from __future__ import annotations

import json
import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from src.v2.config import ARTIFACTS_DIR, DATA_DIR, REPO_ROOT
from src.v2.data import load_fd001_training, load_split_manifest
from src.v2.export_onnx import PARITY_ATOL, PARITY_RTOL
from src.v2.features import Stage1Preprocessor
from src.v2.models import MLPRegressor, load_torch_artifact


STAGE2_DIR = REPO_ROOT / "models" / "v2" / "stage2"


def test_unit_synthetic_mlp_onnx_export_and_parity(tmp_path):
    """Unit test: export a small synthetic MLP and verify dynamic batching & parity."""
    torch.manual_seed(7)
    model = MLPRegressor(input_dim=6, hidden_dims=(16, 8), dropout=0.0)
    model.eval()

    onnx_path = tmp_path / "synthetic_mlp.onnx"
    dummy = torch.randn(1, 6, dtype=torch.float32)
    batch_dim = torch.export.Dim("batch_size", min=1)
    torch.onnx.export(
        model,
        (dummy,),
        str(onnx_path),
        input_names=["input"],
        output_names=["rul_pred"],
        dynamic_shapes={"x": {0: batch_dim}},
        opset_version=18,
        dynamo=True,
    )

    loaded = onnx.load(str(onnx_path))
    onnx.checker.check_model(loaded)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name

    rng = np.random.default_rng(11)
    for bs in (1, 5, 32):
        x_np = rng.normal(size=(bs, 6)).astype(np.float32)
        with torch.no_grad():
            t_out = model(torch.from_numpy(x_np)).numpy()
        o_out = session.run([out_name], {in_name: x_np})[0]
        assert o_out.shape == (bs, 1)
        np.testing.assert_allclose(o_out, t_out, rtol=PARITY_RTOL, atol=PARITY_ATOL)


def test_saved_stage2_onnx_fp32_graph_and_dynamic_batches():
    """Artifact unit test: validate saved mlp_fp32.onnx and CPUExecutionProvider."""
    onnx_path = STAGE2_DIR / "mlp_fp32.onnx"
    if not onnx_path.exists():
        pytest.skip("Stage 2 ONNX artifact not generated yet.")

    model = onnx.load(str(onnx_path))
    onnx.checker.check_model(model)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert "CPUExecutionProvider" in session.get_providers()

    features_payload = json.loads(
        (ARTIFACTS_DIR / "mlp" / "features.json").read_text(encoding="utf-8")
    )
    n_features = len(features_payload["features"])
    in_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name

    rng = np.random.default_rng(123)
    for bs in (1, 4, 32, 128):
        x = rng.normal(size=(bs, n_features)).astype(np.float32)
        out = session.run([out_name], {in_name: x})[0]
        assert out.shape == (bs, 1)
        assert np.isfinite(out).all()


@pytest.mark.skipif(
    not (DATA_DIR / "train_FD001.txt").exists(),
    reason="FD001 training dataset required for integration parity test.",
)
def test_integration_stage2_onnx_fp32_parity_on_fd001_validation():
    """Dataset integration test: verify PyTorch vs ONNX FP32 parity on held-out FD001 rows."""
    onnx_path = STAGE2_DIR / "mlp_fp32.onnx"
    if not onnx_path.exists():
        pytest.skip("Stage 2 ONNX artifact not generated yet.")

    preproc = Stage1Preprocessor.load(ARTIFACTS_DIR / "preprocessing.joblib")
    manifest = load_split_manifest(ARTIFACTS_DIR / "split_manifest.json")
    mlp_model, _, _ = load_torch_artifact(ARTIFACTS_DIR / "mlp")
    mlp_model.eval()

    df = load_fd001_training()
    val_df = (
        df[df["unit"].isin(set(manifest["val_units"]))]
        .sort_values(["unit", "cycle"])
        .reset_index(drop=True)
    )
    x_val = preproc.transform_tabular(val_df)

    with torch.no_grad():
        torch_raw = mlp_model(torch.from_numpy(np.array(x_val, copy=True))).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    onnx_raw = session.run(None, {session.get_inputs()[0].name: x_val})[0]

    np.testing.assert_allclose(onnx_raw, torch_raw, rtol=PARITY_RTOL, atol=PARITY_ATOL)
