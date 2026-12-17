"""Unit and artifact tests for OnnxRulPredictor, benchmarks, and model selection."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.v2.config import ARTIFACTS_DIR, REPO_ROOT
from src.v2.runtime import OnnxRulPredictor, RuntimeValidationError
from src.v2.select_and_test import select_onnx_model


STAGE2_ARTIFACTS = REPO_ROOT / "models" / "v2" / "stage2"
STAGE2_REPORTS = REPO_ROOT / "reports" / "v2" / "stage2"


def _make_sample_reading(features: list[str], cycle: int = 50) -> dict[str, float]:
    return {
        feat: (float(cycle) if feat == "cycle" else 1.0)
        for feat in features
    }


def test_runtime_feature_order_and_invalid_inputs():
    """Unit/artifact test: verify OnnxRulPredictor feature permutation invariance & validation."""
    onnx_path = STAGE2_ARTIFACTS / "mlp_fp32.onnx"
    preproc_path = ARTIFACTS_DIR / "preprocessing.joblib"
    features_path = ARTIFACTS_DIR / "mlp" / "features.json"
    if not onnx_path.exists():
        pytest.skip("Stage 2 ONNX artifact not generated yet.")

    predictor = OnnxRulPredictor(
        onnx_path=onnx_path,
        preprocessing_path=preproc_path,
        features_path=features_path,
        model_format="onnx_fp32",
        intra_op_num_threads=2,
        inter_op_num_threads=1,
    )
    sample = _make_sample_reading(predictor.features, cycle=50)
    reversed_sample = {k: sample[k] for k in reversed(list(sample.keys()))}

    res_a = predictor.predict_one(sample)
    res_b = predictor.predict_one(reversed_sample)
    assert res_a.predicted_rul_cycles == pytest.approx(res_b.predicted_rul_cycles, abs=1e-6)
    assert res_a.predicted_rul_cycles >= 0.0
    assert res_a.execution_provider == "CPUExecutionProvider"

    # Batch prediction with DataFrame
    df = pd.DataFrame([sample, reversed_sample])
    batch_res = predictor.predict_batch(df)
    assert batch_res.batch_size == 2
    assert len(batch_res.predictions_rul_cycles) == 2

    # Missing feature rejected
    missing = dict(sample)
    missing.pop(predictor.features[0])
    with pytest.raises(RuntimeValidationError, match="Missing required features"):
        predictor.predict_one(missing)

    # NaN rejected
    nan_sample = dict(sample)
    nan_sample[predictor.features[0]] = float("nan")
    with pytest.raises(RuntimeValidationError, match="Non-finite"):
        predictor.predict_one(nan_sample)

    # Inf rejected
    inf_sample = dict(sample)
    inf_sample[predictor.features[0]] = float("inf")
    with pytest.raises(RuntimeValidationError, match="Non-finite"):
        predictor.predict_one(inf_sample)

    # Invalid cycle rejected
    bad_cycle = dict(sample)
    bad_cycle["cycle"] = 0
    with pytest.raises(RuntimeValidationError, match="Cycle"):
        predictor.predict_one(bad_cycle)


def test_runtime_imports_do_not_load_torch_or_lightgbm():
    """Verify OnnxRulPredictor works offline without importing torch or lightgbm."""
    code = (
        "import sys; "
        "from src.v2.runtime import OnnxRulPredictor; "
        "assert 'torch' not in sys.modules; "
        "assert 'lightgbm' not in sys.modules; "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip() == "OK"


def test_unit_model_selection_logic_respects_budget_and_variability():
    """Unit test: verify accuracy-budget rejection and variability tie-breaking."""
    fp32_mae = 21.85139
    fp32_rmse = 28.21448

    # Case 1: Dynamic INT8 exceeds MAE budget (> +0.50) and must be rejected.
    summary_reject = [
        {
            "runtime": "onnx_fp32",
            "mode": "model_only",
            "mae_cycles": fp32_mae,
            "rmse_cycles": fp32_rmse,
            "single_p95_ms_mean": 0.050,
            "single_p95_ms_std": 0.005,
            "single_p95_ms_min": 0.045,
            "single_p95_ms_max": 0.055,
            "incremental_peak_rss_mb_mean": 10.0,
            "total_bundle_bytes": 10139,
        },
        {
            "runtime": "onnx_int8_dynamic",
            "mode": "model_only",
            "mae_cycles": fp32_mae + 0.65,
            "rmse_cycles": fp32_rmse + 0.20,
            "single_p95_ms_mean": 0.020,
            "single_p95_ms_std": 0.002,
            "single_p95_ms_min": 0.018,
            "single_p95_ms_max": 0.022,
            "incremental_peak_rss_mb_mean": 9.0,
            "total_bundle_bytes": 11683,
        },
    ]
    sel1 = select_onnx_model(summary_reject, fp32_mae, fp32_rmse)
    assert sel1["selected_runtime"] == "onnx_fp32"
    dyn_entry = [c for c in sel1["candidates"] if c["runtime"] == "onnx_int8_dynamic"][0]
    assert dyn_entry["eligible"] is False

    # Case 2: Overlapping p95 variability resolves via smaller bundle size.
    summary_tie = [
        {
            "runtime": "onnx_fp32",
            "mode": "model_only",
            "mae_cycles": fp32_mae,
            "rmse_cycles": fp32_rmse,
            "single_p95_ms_mean": 0.052,
            "single_p95_ms_std": 0.008,
            "single_p95_ms_min": 0.044,
            "single_p95_ms_max": 0.060,
            "incremental_peak_rss_mb_mean": 10.5,
            "total_bundle_bytes": 10139,
        },
        {
            "runtime": "onnx_int8_static_qdq",
            "mode": "model_only",
            "mae_cycles": fp32_mae + 0.10,
            "rmse_cycles": fp32_rmse + 0.10,
            "single_p95_ms_mean": 0.050,
            "single_p95_ms_std": 0.008,
            "single_p95_ms_min": 0.043,
            "single_p95_ms_max": 0.058,
            "incremental_peak_rss_mb_mean": 11.0,
            "total_bundle_bytes": 15704,
        },
    ]
    sel2 = select_onnx_model(summary_tie, fp32_mae, fp32_rmse)
    assert sel2["latency_comparison_status"] == "inconclusive_within_variability"
    assert sel2["selected_runtime"] == "onnx_fp32"


def test_benchmark_outputs_and_selection_manifest_schema():
    """Artifact check: verify benchmark JSON/CSV and frozen selection manifest structure."""
    bench_json = STAGE2_REPORTS / "benchmark_results.json"
    bench_csv = STAGE2_REPORTS / "benchmark_results.csv"
    sel_path = STAGE2_ARTIFACTS / "selection_manifest.json"
    if not (bench_json.exists() and bench_csv.exists() and sel_path.exists()):
        pytest.skip("Stage 2 benchmark/selection outputs not generated yet.")

    bench = json.loads(bench_json.read_text(encoding="utf-8"))
    assert bench["methodology"]["independent_runs_per_config"] >= 3
    assert len(bench["summary"]) >= 6

    df = pd.read_csv(bench_csv)
    expected_cols = {
        "runtime",
        "mode",
        "runs",
        "mae_cycles",
        "rmse_cycles",
        "single_p50_ms_mean",
        "single_p95_ms_mean",
        "single_p95_ms_std",
        "baseline_rss_mb_mean",
        "total_process_rss_mb_mean",
        "incremental_rss_mb_mean",
        "sampled_peak_rss_mb_mean",
        "total_bundle_bytes",
    }
    assert expected_cols.issubset(set(df.columns))

    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    assert sel["frozen_before_official_test"] is True
    assert sel["selected_onnx_sha256"]
    assert "preprocessing" in sel["artifact_hashes"]
    assert "onnx_fp32_external_data" in sel["artifact_hashes"]
    assert sel["selected_external_data_files"] == ["models/v2/stage2/mlp_fp32.onnx.data"]
    assert sel["selected_model_total_bytes"] == 8147 + 13056
    assert sel["selected_bundle_total_bytes"] == 8147 + 13056 + 1992

    fp32_bench = df[(df["runtime"] == "onnx_fp32") & (df["mode"] == "model_only")].iloc[0]
    assert int(fp32_bench["model_artifact_bytes"]) == 21203
    assert int(fp32_bench["total_bundle_bytes"]) == 23195
