"""Pre-registered ONNX model selection, manifest freezing, and locked FD001 test evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.v2.config import ARTIFACTS_DIR, DATA_DIR, EXPECTED_COLUMNS, REPO_ROOT, Stage1Config
from src.v2.data import validate_cmapss_dataframe
from src.v2.export_onnx import get_onnx_artifact_breakdown
from src.v2.features import Stage1Preprocessor
from src.v2.models import load_torch_artifact, predict_torch
from src.v2.runtime import OnnxRulPredictor


STAGE2_ARTIFACTS_DIR = REPO_ROOT / "models" / "v2" / "stage2"
STAGE2_REPORTS_DIR = REPO_ROOT / "reports" / "v2" / "stage2"

MAE_DEGRADATION_BUDGET = 0.50
RMSE_DEGRADATION_BUDGET = 0.75


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_onnx_model(
    benchmark_summary: list[dict[str, Any]],
    exact_fp32_mae: float,
    exact_fp32_rmse: float,
    mae_budget: float = MAE_DEGRADATION_BUDGET,
    rmse_budget: float = RMSE_DEGRADATION_BUDGET,
) -> dict[str, Any]:
    """
    Apply pre-registered reproducible selection criteria on validation benchmarks.

    Rule:
    1. Filter ONNX candidates passing CPUExecutionProvider and BOTH exact eligibility
       limits: val_mae <= exact_fp32_mae + mae_budget and val_rmse <= exact_fp32_rmse + rmse_budget.
    2. Rank by single-reading model-only p95 latency (mean across independent runs).
    3. If the top candidates have overlapping [min, max] p95 ranges or delta <= max(std),
       mark the latency difference inconclusive and break ties by incremental peak RSS
       and complete serialized bundle size.
    """
    max_allowed_mae = exact_fp32_mae + mae_budget
    max_allowed_rmse = exact_fp32_rmse + rmse_budget

    onnx_rows = [
        row
        for row in benchmark_summary
        if row["mode"] == "model_only" and str(row["runtime"]).startswith("onnx_")
    ]
    if not onnx_rows:
        raise ValueError("No ONNX candidate rows found in benchmark_summary.")

    e2e_lookup = {
        row["runtime"]: row
        for row in benchmark_summary
        if row["mode"] == "end_to_end" and str(row["runtime"]).startswith("onnx_")
    }

    evaluated: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []
    for row in onnx_rows:
        mae_ok = float(row["mae_cycles"]) <= max_allowed_mae
        rmse_ok = float(row["rmse_cycles"]) <= max_allowed_rmse
        is_eligible = mae_ok and rmse_ok
        e2e_row = e2e_lookup.get(row["runtime"], {})
        entry = {
            "runtime": row["runtime"],
            "mae_cycles": float(row["mae_cycles"]),
            "rmse_cycles": float(row["rmse_cycles"]),
            "mae_eligible": mae_ok,
            "rmse_eligible": rmse_ok,
            "eligible": is_eligible,
            "model_only_p95_ms_mean": float(row["single_p95_ms_mean"]),
            "model_only_p95_ms_std": float(row["single_p95_ms_std"]),
            "model_only_p95_ms_min": float(row["single_p95_ms_min"]),
            "model_only_p95_ms_max": float(row["single_p95_ms_max"]),
            "end_to_end_p95_ms_mean": float(e2e_row.get("single_p95_ms_mean", 0.0)),
            "incremental_peak_rss_mb_mean": float(row["incremental_peak_rss_mb_mean"]),
            "total_bundle_bytes": int(row["total_bundle_bytes"]),
        }
        evaluated.append(entry)
        if is_eligible:
            eligible.append(entry)

    if not eligible:
        raise RuntimeError(
            "No ONNX candidate met the pre-registered accuracy eligibility limits."
        )

    by_p95 = sorted(eligible, key=lambda item: item["model_only_p95_ms_mean"])
    fastest = by_p95[0]

    # Identify all candidates whose single-reading p95 falls within benchmark variability
    # of the fastest candidate (overlapping [min, max] or delta <= max(std_a, std_b)).
    inconclusive_group = []
    for cand in by_p95:
        delta = abs(cand["model_only_p95_ms_mean"] - fastest["model_only_p95_ms_mean"])
        max_std = max(cand["model_only_p95_ms_std"], fastest["model_only_p95_ms_std"])
        overlaps = (
            cand["model_only_p95_ms_min"] <= fastest["model_only_p95_ms_max"]
            and fastest["model_only_p95_ms_min"] <= cand["model_only_p95_ms_max"]
        )
        if delta <= max_std or overlaps:
            inconclusive_group.append(cand)

    if len(inconclusive_group) > 1:
        latency_status = "inconclusive_within_variability"
        # Tie-break by complete bundle size, then incremental peak RSS.
        selected = sorted(
            inconclusive_group,
            key=lambda item: (
                item["total_bundle_bytes"],
                item["incremental_peak_rss_mb_mean"],
                item["model_only_p95_ms_mean"],
            ),
        )[0]
    else:
        latency_status = "decisive_p95_winner"
        selected = fastest

    return {
        "eligibility_thresholds": {
            "exact_pytorch_fp32_mae": exact_fp32_mae,
            "exact_pytorch_fp32_rmse": exact_fp32_rmse,
            "mae_degradation_budget": mae_budget,
            "rmse_degradation_budget": rmse_budget,
            "max_allowed_mae": max_allowed_mae,
            "max_allowed_rmse": max_allowed_rmse,
        },
        "candidates": evaluated,
        "latency_comparison_status": latency_status,
        "selected_runtime": selected["runtime"],
        "selection_rationale": (
            f"Selected {selected['runtime']} under pre-registered rule "
            f"(status={latency_status}, val_MAE={selected['mae_cycles']:.4f}, "
            f"val_RMSE={selected['rmse_cycles']:.4f}, "
            f"model_only_p95={selected['model_only_p95_ms_mean']:.4f} ms, "
            f"bundle_bytes={selected['total_bundle_bytes']})."
        ),
    }


def freeze_selection_manifest(
    stage1_dir: Path = ARTIFACTS_DIR,
    stage2_dir: Path = STAGE2_ARTIFACTS_DIR,
    reports_dir: Path = STAGE2_REPORTS_DIR,
) -> dict[str, Any]:
    """Freeze selection decision, quantization settings, thresholds, and SHA-256 hashes."""
    bench_report = json.loads(
        (reports_dir / "benchmark_results.json").read_text(encoding="utf-8")
    )
    quant_cfg = json.loads(
        (stage2_dir / "quantization_config.json").read_text(encoding="utf-8")
    )
    exact_pt = bench_report["exact_pytorch_fp32_validation"]

    selection = select_onnx_model(
        benchmark_summary=bench_report["summary"],
        exact_fp32_mae=float(exact_pt["mae_cycles"]),
        exact_fp32_rmse=float(exact_pt["rmse_cycles"]),
    )

    runtime_to_path = {
        "onnx_fp32": stage2_dir / "mlp_fp32.onnx",
        "onnx_int8_dynamic": stage2_dir / "mlp_int8_dynamic.onnx",
        "onnx_int8_static_qdq": stage2_dir / "mlp_int8_static_qdq.onnx",
    }
    selected_path = runtime_to_path[selection["selected_runtime"]]
    selected_breakdown = get_onnx_artifact_breakdown(selected_path)
    preproc_bytes = (stage1_dir / "preprocessing.joblib").stat().st_size

    artifact_paths = {
        "preprocessing": stage1_dir / "preprocessing.joblib",
        "stage1_split_manifest": stage1_dir / "split_manifest.json",
        "stage1_mlp_weights": stage1_dir / "mlp" / "weights.pt",
        "stage1_lightgbm": stage1_dir / "lightgbm" / "model.joblib",
        "onnx_fp32": stage2_dir / "mlp_fp32.onnx",
        "onnx_fp32_external_data": stage2_dir / "mlp_fp32.onnx.data",
        "onnx_int8_dynamic": stage2_dir / "mlp_int8_dynamic.onnx",
        "onnx_int8_static_qdq": stage2_dir / "mlp_int8_static_qdq.onnx",
    }
    artifact_hashes = {
        name: {
            "path": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for name, path in artifact_paths.items()
        if path.exists()
    }

    manifest = {
        "frozen_before_official_test": True,
        "clip_negative_rul": Stage1Config().clip_negative_rul,
        "selected_runtime": selection["selected_runtime"],
        "selected_onnx_path": str(selected_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "selected_onnx_sha256": sha256_file(selected_path),
        "selected_external_data_files": selected_breakdown["external_data_files"],
        "selected_external_data_hashes": {
            ext_rel: sha256_file(REPO_ROOT / ext_rel)
            for ext_rel in selected_breakdown["external_data_files"]
        },
        "selected_model_total_bytes": selected_breakdown["total_model_bytes"],
        "selected_bundle_total_bytes": selected_breakdown["total_model_bytes"] + preproc_bytes,
        "selection_details": selection,
        "quantization_summary": {
            "dynamic_int8_supported": quant_cfg.get("dynamic_int8", {}).get("supported", False),
            "static_qdq_int8_supported": quant_cfg.get("static_qdq_int8", {}).get("supported", False),
        },
        "artifact_hashes": artifact_hashes,
    }
    manifest_path = stage2_dir / "selection_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def run_locked_official_test(
    stage1_dir: Path = ARTIFACTS_DIR,
    stage2_dir: Path = STAGE2_ARTIFACTS_DIR,
    reports_dir: Path = STAGE2_REPORTS_DIR,
    data_dir: Path = DATA_DIR,
) -> dict[str, Any]:
    """Run locked official FD001 final-cycle test evaluation using frozen manifest."""
    cfg = Stage1Config()
    torch.set_num_threads(cfg.cpu_threads)

    manifest_path = stage2_dir / "selection_manifest.json"
    selection_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not selection_manifest.get("frozen_before_official_test"):
        raise RuntimeError("Selection manifest must be frozen prior to official test.")

    selected_onnx_path = REPO_ROOT / selection_manifest["selected_onnx_path"]
    if sha256_file(selected_onnx_path) != selection_manifest["selected_onnx_sha256"]:
        raise RuntimeError("Selected ONNX artifact hash mismatch!")

    for ext_rel, expected_hash in selection_manifest.get(
        "selected_external_data_hashes", {}
    ).items():
        ext_path = REPO_ROOT / ext_rel
        if not ext_path.exists():
            raise RuntimeError(f"Selected ONNX external data file missing: {ext_rel}")
        if sha256_file(ext_path) != expected_hash:
            raise RuntimeError(f"Selected ONNX external data hash mismatch: {ext_rel}")

    preproc_path = stage1_dir / "preprocessing.joblib"
    if (
        sha256_file(preproc_path)
        != selection_manifest["artifact_hashes"]["preprocessing"]["sha256"]
    ):
        raise RuntimeError("Preprocessing artifact hash mismatch!")

    # Load official FD001 test set and true RUL labels.
    test_df = pd.read_csv(
        data_dir / "test_FD001.txt",
        sep=r"\s+",
        header=None,
        names=EXPECTED_COLUMNS,
    )
    validate_cmapss_dataframe(test_df)

    official_rul = pd.read_csv(
        data_dir / "RUL_FD001.txt",
        sep=r"\s+",
        header=None,
        names=["RUL"],
    )["RUL"].to_numpy(dtype=np.float64)

    test_df = test_df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    last_cycles = (
        test_df.groupby("unit", sort=True)
        .tail(1)
        .sort_values("unit")
        .reset_index(drop=True)
    )
    assert len(last_cycles) == len(official_rul) == 100
    assert last_cycles["unit"].is_unique

    preprocessor = Stage1Preprocessor.load(preproc_path)

    # 1. Selected Stage 2 ONNX model
    predictor = OnnxRulPredictor(
        onnx_path=selected_onnx_path,
        preprocessing_path=preproc_path,
        model_format=selection_manifest["selected_runtime"],
        intra_op_num_threads=cfg.cpu_threads,
        inter_op_num_threads=1,
        clip_negative_rul=cfg.clip_negative_rul,
    )
    onnx_res = predictor.predict_batch(last_cycles)
    onnx_preds = np.asarray(onnx_res.predictions_rul_cycles, dtype=np.float64)

    # 2. PyTorch MLP FP32 reference (Stage 1)
    mlp_model, _, _ = load_torch_artifact(stage1_dir / "mlp")
    x_test_scaled = preprocessor.transform_tabular(last_cycles)
    pt_preds = predict_torch(
        mlp_model,
        x_test_scaled,
        clip_negative=cfg.clip_negative_rul,
    ).astype(np.float64)

    # 3. Stage 1 LightGBM reference
    lgb_bundle = joblib.load(stage1_dir / "lightgbm" / "model.joblib")
    x_test_unscaled = preprocessor.transform_unscaled(last_cycles)
    lgb_raw = lgb_bundle["model"].predict(x_test_unscaled)
    lgb_preds = np.clip(np.asarray(lgb_raw, dtype=np.float64), 0.0, None)

    rows = []
    for label, preds in [
        (f"Selected Stage 2 ({selection_manifest['selected_runtime']})", onnx_preds),
        ("Reference Stage 1 PyTorch MLP FP32", pt_preds),
        ("Reference Stage 1 LightGBM (80 train engines)", lgb_preds),
    ]:
        mae = float(mean_absolute_error(official_rul, preds))
        rmse = float(np.sqrt(mean_squared_error(official_rul, preds)))
        rows.append(
            {
                "model": label,
                "test_engines": int(len(last_cycles)),
                "evaluation_protocol": "Final observed cycle per official FD001 test engine",
                "MAE_cycles": mae,
                "RMSE_cycles": rmse,
            }
        )

    results_df = pd.DataFrame(rows)
    results_df.to_csv(reports_dir / "official_test_results.csv", index=False)

    summary = {
        "dataset": "FD001 official test set (final observed cycle per engine)",
        "test_engines": int(len(last_cycles)),
        "selected_runtime": selection_manifest["selected_runtime"],
        "selected_onnx_sha256": selection_manifest["selected_onnx_sha256"],
        "onnx_vs_pytorch_test_max_abs_diff": float(np.max(np.abs(onnx_preds - pt_preds))),
        "results": rows,
    }
    (reports_dir / "official_test_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    manifest = freeze_selection_manifest()
    print("=== Frozen Selection Manifest ===")
    print(json.dumps(manifest["selection_details"], indent=2))
    test_summary = run_locked_official_test()
    print("\n=== Locked Official FD001 Test Evaluation ===")
    print(pd.DataFrame(test_summary["results"]).round(4).to_string(index=False))
