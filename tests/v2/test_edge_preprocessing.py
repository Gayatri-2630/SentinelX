"""Unit and integration tests for lightweight NumPy edge preprocessing and runtime."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from src.v2.config import ARTIFACTS_DIR, DATA_DIR, REPO_ROOT
from src.v2.data import load_fd001_training, load_split_manifest
from src.v2.edge_preprocessing import (
    PREPROC_PARITY_ATOL,
    PREPROC_PARITY_RTOL,
    PRED_PARITY_ATOL,
    PRED_PARITY_RTOL,
    EdgeValidationError,
    NumpyEdgePreprocessor,
)
from src.v2.edge_runtime import EdgeOnnxRulPredictor
from src.v2.features import Stage1Preprocessor
from src.v2.runtime import OnnxRulPredictor


STAGE2_DIR = REPO_ROOT / "models" / "v2" / "stage2"
STAGE3_DIR = REPO_ROOT / "models" / "v2" / "stage3"


def _sample_reading(features: list[str], cycle: int = 25) -> dict[str, float]:
    return {f: (float(cycle) if f == "cycle" else 1.5) for f in features}


def test_edge_runtime_imports_zero_heavy_dependencies():
    """Verify EdgeOnnxRulPredictor never imports pandas, sklearn, torch, joblib, or lightgbm."""
    code = "\n".join([
        "import sys",
        "from src.v2.edge_runtime import EdgeOnnxRulPredictor",
        "rt = EdgeOnnxRulPredictor('models/v2/stage2/mlp_fp32.onnx', 'models/v2/stage3/edge_preprocessor.json')",
        "r = rt.predict_one({f: (10.0 if f == 'cycle' else 1.0) for f in rt.features})",
        "assert r.predicted_rul_cycles >= 0.0",
        "for mod in ('pandas', 'sklearn', 'torch', 'joblib', 'lightgbm'):",
        "    assert mod not in sys.modules, f'Unexpected heavy module: {mod}'",
        "print('OK')",
    ])
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"


def test_edge_preprocessor_single_batch_permutation_and_validation():
    preproc_path = STAGE3_DIR / "edge_preprocessor.json"
    if not preproc_path.exists():
        pytest.skip("edge_preprocessor.json not generated yet.")

    preproc = NumpyEdgePreprocessor.from_json(preproc_path)
    sample = _sample_reading(preproc.active_features, cycle=42)
    shuffled = {k: sample[k] for k in reversed(list(sample.keys()))}

    x_one = preproc.transform_one(sample)
    x_shuf = preproc.transform_one(shuffled)
    x_batch = preproc.transform_batch([sample, shuffled])
    x_arr = preproc.transform_batch(
        np.array([[sample[k] for k in reversed(preproc.active_features)]]),
        feature_names=list(reversed(preproc.active_features)),
    )

    assert x_one.shape == (1, len(preproc.active_features))
    assert x_one.dtype == np.float32
    np.testing.assert_allclose(x_one, x_shuf, atol=1e-7)
    np.testing.assert_allclose(x_batch[0:1], x_one, atol=1e-7)
    np.testing.assert_allclose(x_arr, x_one, atol=1e-7)

    # Validation errors
    missing = dict(sample)
    missing.pop(preproc.active_features[0])
    with pytest.raises(EdgeValidationError, match="Missing"):
        preproc.transform_one(missing)

    nan_sample = dict(sample)
    nan_sample[preproc.active_features[0]] = float("nan")
    with pytest.raises(EdgeValidationError, match="Non-finite"):
        preproc.transform_one(nan_sample)

    bad_cycle = dict(sample)
    bad_cycle["cycle"] = 0
    with pytest.raises(EdgeValidationError, match="Cycle"):
        preproc.transform_one(bad_cycle)


@pytest.mark.skipif(
    not (DATA_DIR / "train_FD001.txt").exists(),
    reason="FD001 training dataset required for integration parity test.",
)
def test_integration_edge_preprocessing_and_prediction_parity():
    edge_preproc_path = STAGE3_DIR / "edge_preprocessor.json"
    if not edge_preproc_path.exists():
        pytest.skip("edge_preprocessor.json not generated yet.")

    manifest = load_split_manifest(ARTIFACTS_DIR / "split_manifest.json")
    df = load_fd001_training()
    val_df = (
        df[df["unit"].isin(set(manifest["val_units"]))]
        .sort_values(["unit", "cycle"])
        .reset_index(drop=True)
    )
    records = val_df.to_dict(orient="records")

    s1_preproc = Stage1Preprocessor.load(ARTIFACTS_DIR / "preprocessing.joblib")
    edge_preproc = NumpyEdgePreprocessor.from_json(edge_preproc_path)

    x_s1 = s1_preproc.transform_tabular(val_df)
    x_edge = edge_preproc.transform_batch(records)
    np.testing.assert_allclose(x_edge, x_s1, rtol=PREPROC_PARITY_RTOL, atol=PREPROC_PARITY_ATOL)

    sel = json.loads((STAGE2_DIR / "selection_manifest.json").read_text(encoding="utf-8"))
    onnx_path = REPO_ROOT / sel["selected_onnx_path"]

    s2_rt = OnnxRulPredictor(onnx_path, ARTIFACTS_DIR / "preprocessing.joblib")
    edge_rt = EdgeOnnxRulPredictor(onnx_path, edge_preproc_path)

    s2_res = s2_rt.predict_batch(val_df)
    edge_res = edge_rt.predict_batch(records)
    np.testing.assert_allclose(
        edge_res.predictions_rul_cycles,
        s2_res.predictions_rul_cycles,
        rtol=PRED_PARITY_RTOL,
        atol=PRED_PARITY_ATOL,
    )
