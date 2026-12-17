"""Export Stage 1 PyTorch MLP to ONNX FP32 and verify numerical parity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch

from src.v2.config import ARTIFACTS_DIR, REPO_ROOT, Stage1Config
from src.v2.data import load_fd001_training, load_split_manifest
from src.v2.features import Stage1Preprocessor
from src.v2.models import load_torch_artifact, postprocess_rul_predictions


STAGE2_ARTIFACTS_DIR = REPO_ROOT / "models" / "v2" / "stage2"
STAGE2_REPORTS_DIR = REPO_ROOT / "reports" / "v2" / "stage2"

PARITY_ATOL = 1e-4
PARITY_RTOL = 1e-5


def get_onnx_artifact_breakdown(onnx_path: Path) -> dict[str, Any]:
    """Compute ONNX graph size plus any referenced external tensor data files."""
    model = onnx.load(str(onnx_path), load_external_data=False)
    external_names: list[str] = []
    seen: set[str] = set()
    for init in model.graph.initializer:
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
        if not ext_path.exists():
            raise FileNotFoundError(
                f"Referenced ONNX external data file not found: {ext_path}"
            )
        ext_files.append(str(ext_path.relative_to(REPO_ROOT)).replace("\\", "/"))
        ext_bytes += ext_path.stat().st_size

    return {
        "graph_file_size_bytes": graph_bytes,
        "external_data_files": ext_files,
        "external_data_bytes": ext_bytes,
        "total_model_bytes": graph_bytes + ext_bytes,
    }


def export_mlp_to_onnx(
    stage1_dir: Path = ARTIFACTS_DIR,
    stage2_dir: Path = STAGE2_ARTIFACTS_DIR,
    reports_dir: Path = STAGE2_REPORTS_DIR,
    atol: float = PARITY_ATOL,
    rtol: float = PARITY_RTOL,
) -> dict[str, Any]:
    """Export frozen Stage 1 MLPRegressor to ONNX FP32 and verify parity."""
    cfg = Stage1Config()
    torch.set_num_threads(cfg.cpu_threads)

    stage2_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen Stage 1 preprocessing, split manifest, and MLP weights.
    preprocessor = Stage1Preprocessor.load(stage1_dir / "preprocessing.joblib")
    manifest = load_split_manifest(stage1_dir / "split_manifest.json")
    mlp_dir = stage1_dir / "mlp"
    mlp_model, model_kwargs, mlp_features = load_torch_artifact(mlp_dir)
    mlp_config = json.loads((mlp_dir / "config.json").read_text(encoding="utf-8"))

    if mlp_features != preprocessor.active_features_:
        raise ValueError("Feature mismatch between Stage 1 MLP and preprocessor.")

    input_dim = len(mlp_features)
    if int(model_kwargs["input_dim"]) != input_dim:
        raise ValueError(
            f"MLP input_dim ({model_kwargs['input_dim']}) != active features ({input_dim})."
        )

    mlp_model.eval()
    onnx_path = stage2_dir / "mlp_fp32.onnx"
    dummy_input = torch.randn(1, input_dim, dtype=torch.float32)

    exporter_used = "dynamo_export"
    try:
        batch_dim = torch.export.Dim("batch_size", min=1)
        torch.onnx.export(
            mlp_model,
            (dummy_input,),
            str(onnx_path),
            input_names=["input"],
            output_names=["rul_pred"],
            dynamic_shapes={"x": {0: batch_dim}},
            opset_version=18,
            dynamo=True,
        )
    except Exception:
        exporter_used = "torchscript_export_fallback"
        torch.onnx.export(
            mlp_model,
            dummy_input,
            str(onnx_path),
            input_names=["input"],
            output_names=["rul_pred"],
            dynamic_axes={"input": {0: "batch_size"}, "rul_pred": {0: "batch_size"}},
            opset_version=17,
            dynamo=False,
        )

    # Validate ONNX graph structure and account for any external data files.
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    size_breakdown = get_onnx_artifact_breakdown(onnx_path)

    graph_ops = [node.op_type for node in onnx_model.graph.node]
    opset_imports = [
        {"domain": imp.domain or "ai.onnx", "version": int(imp.version)}
        for imp in onnx_model.opset_import
    ]

    # Create CPUExecutionProvider session.
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = cfg.cpu_threads
    sess_opts.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()[0]

    # Held-out validation parity verification (official test untouched).
    df = load_fd001_training()
    val_units = set(manifest["val_units"])
    val_df = (
        df[df["unit"].isin(val_units)]
        .sort_values(["unit", "cycle"])
        .reset_index(drop=True)
    )
    X_val = preprocessor.transform_tabular(val_df)
    if not np.isfinite(X_val).all():
        raise ValueError("Non-finite values in transformed validation inputs.")

    with torch.no_grad():
        torch_raw = (
            mlp_model(torch.from_numpy(np.array(X_val, dtype=np.float32, copy=True)))
            .numpy()
        )
    onnx_raw = session.run([output_meta.name], {input_meta.name: X_val})[0]

    if torch_raw.shape != (len(val_df), 1) or onnx_raw.shape != (len(val_df), 1):
        raise ValueError(
            f"Unexpected raw output shapes: torch={torch_raw.shape}, onnx={onnx_raw.shape}"
        )
    if not np.isfinite(onnx_raw).all():
        raise ValueError("Non-finite ONNX FP32 output detected.")

    raw_abs_diff = np.abs(torch_raw - onnx_raw)
    raw_max_abs_diff = float(raw_abs_diff.max())
    raw_mean_abs_diff = float(raw_abs_diff.mean())

    np.testing.assert_allclose(onnx_raw, torch_raw, rtol=rtol, atol=atol)

    # Check postprocessed (clipped) parity as well.
    torch_clipped = postprocess_rul_predictions(torch_raw, clip_negative=cfg.clip_negative_rul)
    onnx_clipped = postprocess_rul_predictions(onnx_raw, clip_negative=cfg.clip_negative_rul)
    clipped_abs_diff = np.abs(torch_clipped - onnx_clipped)
    clipped_max_abs_diff = float(clipped_abs_diff.max())
    clipped_mean_abs_diff = float(clipped_abs_diff.mean())
    np.testing.assert_allclose(onnx_clipped, torch_clipped, rtol=rtol, atol=atol)

    # Verify dynamic batch sizes: 1, 16, 128, 1024.
    batch_checks = []
    for bs in (1, 16, 128, 1024):
        x_batch = X_val[:bs]
        with torch.no_grad():
            t_out = mlp_model(torch.from_numpy(np.array(x_batch, dtype=np.float32, copy=True))).numpy()
        o_out = session.run([output_meta.name], {input_meta.name: x_batch})[0]
        assert o_out.shape == (bs, 1)
        np.testing.assert_allclose(o_out, t_out, rtol=rtol, atol=atol)
        batch_checks.append(
            {
                "batch_size": bs,
                "output_shape": list(o_out.shape),
                "raw_max_abs_diff": float(np.abs(t_out - o_out).max()),
                "passed": True,
            }
        )

    parity_report = {
        "exporter_used": exporter_used,
        "onnx_path": str(onnx_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "onnx_graph_bytes": size_breakdown["graph_file_size_bytes"],
        "onnx_external_data_files": size_breakdown["external_data_files"],
        "onnx_external_data_bytes": size_breakdown["external_data_bytes"],
        "onnx_size_bytes": size_breakdown["total_model_bytes"],
        "opset_imports": opset_imports,
        "graph_ops": graph_ops,
        "execution_providers": session.get_providers(),
        "input_name": input_meta.name,
        "input_shape": list(input_meta.shape),
        "input_type": input_meta.type,
        "output_name": output_meta.name,
        "output_shape": list(output_meta.shape),
        "output_type": output_meta.type,
        "feature_count": input_dim,
        "features": mlp_features,
        "stage1_mlp_trainable_parameters": mlp_config["trainable_parameters"],
        "tolerances": {"atol": atol, "rtol": rtol},
        "validation_rows_checked": int(len(val_df)),
        "raw_max_abs_diff": raw_max_abs_diff,
        "raw_mean_abs_diff": raw_mean_abs_diff,
        "clipped_max_abs_diff": clipped_max_abs_diff,
        "clipped_mean_abs_diff": clipped_mean_abs_diff,
        "dynamic_batch_checks": batch_checks,
        "parity_passed": True,
    }
    (reports_dir / "parity_report.json").write_text(
        json.dumps(parity_report, indent=2),
        encoding="utf-8",
    )
    return parity_report


if __name__ == "__main__":
    report = export_mlp_to_onnx()
    print("=== Stage 2 ONNX FP32 Export & Parity Report ===")
    print(json.dumps(report, indent=2))
