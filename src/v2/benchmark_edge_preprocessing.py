"""Isolated multi-run benchmark comparing Stage 2 ONNX, Stage 3 Edge ONNX, and Hybrid Diagnostic."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.v2.config import ARTIFACTS_DIR, REPO_ROOT, Stage1Config  # noqa: E402
from src.v2.data import load_fd001_training, load_split_manifest  # noqa: E402


STAGE2_ARTIFACTS = REPO_ROOT / "models" / "v2" / "stage2"
STAGE3_ARTIFACTS = REPO_ROOT / "models" / "v2" / "stage3"
STAGE3_REPORTS = REPO_ROOT / "reports" / "v2" / "stage3"

PIPELINES = (
    "stage2_onnx_fp32",
    "stage3_edge_onnx_fp32",
    "stage3_hybrid_diagnostic",
)
NUM_RUNS = 3


def _stats(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0


def _artifact_sizes() -> dict[str, dict[str, int]]:
    onnx_graph = (STAGE2_ARTIFACTS / "mlp_fp32.onnx").stat().st_size
    onnx_data = (STAGE2_ARTIFACTS / "mlp_fp32.onnx.data").stat().st_size
    onnx_total = onnx_graph + onnx_data

    s1_preproc = (ARTIFACTS_DIR / "preprocessing.joblib").stat().st_size
    s3_preproc = (STAGE3_ARTIFACTS / "edge_preprocessor.json").stat().st_size
    ano_model = (REPO_ROOT / "models" / "sentinelx_anomaly_detector.joblib").stat().st_size
    ranges_json = (STAGE3_ARTIFACTS / "sensor_ranges_fd001.json").stat().st_size
    diag_cfg = (STAGE3_ARTIFACTS / "diagnostic_config.json").stat().st_size

    return {
        "stage2_onnx_fp32": {
            "model_bytes": onnx_total,
            "preprocessing_bytes": s1_preproc,
            "auxiliary_bytes": 0,
            "total_bundle_bytes": onnx_total + s1_preproc,
        },
        "stage3_edge_onnx_fp32": {
            "model_bytes": onnx_total,
            "preprocessing_bytes": s3_preproc,
            "auxiliary_bytes": 0,
            "total_bundle_bytes": onnx_total + s3_preproc,
        },
        "stage3_hybrid_diagnostic": {
            "model_bytes": onnx_total,
            "preprocessing_bytes": s3_preproc,
            "auxiliary_bytes": ano_model + ranges_json + diag_cfg,
            "total_bundle_bytes": onnx_total + s3_preproc + ano_model + ranges_json + diag_cfg,
        },
    }


def _plot_comparison(summary_df: pd.DataFrame, reports_dir: Path) -> None:
    labels = summary_df["pipeline"].tolist()
    x = np.arange(len(labels))
    width = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].bar(
        x - width / 2,
        summary_df["single_p50_ms_mean"],
        width,
        yerr=summary_df["single_p50_ms_std"],
        capsize=3,
        label="p50 (median)",
        color="#3182ce",
    )
    axes[0].bar(
        x + width / 2,
        summary_df["single_p95_ms_mean"],
        width,
        yerr=summary_df["single_p95_ms_std"],
        capsize=3,
        label="p95",
        color="#dd6b20",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right")
    axes[0].set_ylabel("Single-Reading Latency (ms)")
    axes[0].set_title("End-to-End Single-Reading Latency (Mean ± SD)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(
        x - width / 2,
        summary_df["steady_parent_rss_mb_mean"],
        width,
        yerr=summary_df["steady_parent_rss_mb_std"],
        capsize=3,
        label="Parent Process RSS (MB)",
        color="#2c7a7b",
    )
    axes[1].bar(
        x + width / 2,
        summary_df["sampled_peak_combined_rss_mb_mean"],
        width,
        yerr=summary_df["sampled_peak_combined_rss_mb_std"],
        capsize=3,
        label="Peak Combined RSS incl. Bridge Child (MB)",
        color="#d69e2e",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15, ha="right")
    axes[1].set_ylabel("Runtime Memory (MB)")
    axes[1].set_title("Isolated Runtime RSS (Parent vs. Parent+Child)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("SentinelX 2.0 Stage 3 — Edge Preprocessing & Hybrid Pipeline Benchmark")
    plt.tight_layout()
    plt.savefig(reports_dir / "edge_preprocessing_comparison.png", dpi=150)
    plt.close(fig)


def run_stage3_benchmarks(
    n_runs: int = NUM_RUNS,
    threads: int | None = None,
    reports_dir: Path = STAGE3_REPORTS,
) -> dict[str, Any]:
    cfg = Stage1Config()
    thread_count = threads or cfg.cpu_threads
    reports_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_split_manifest(ARTIFACTS_DIR / "split_manifest.json")
    val_units = set(manifest["val_units"])
    df = load_fd001_training()
    val_df = (
        df[df["unit"].isin(val_units)]
        .sort_values(["unit", "cycle"])
        .reset_index(drop=True)
    )
    records = val_df.to_dict(orient="records")

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(thread_count)
    env["MKL_NUM_THREADS"] = str(thread_count)
    env["OPENBLAS_NUM_THREADS"] = str(thread_count)
    env["NUMEXPR_NUM_THREADS"] = str(thread_count)

    raw_runs: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        cache_dir = Path(tmp_dir)
        (cache_dir / "val_records.json").write_text(json.dumps(records), encoding="utf-8")

        for pipe in PIPELINES:
            for run_idx in range(1, n_runs + 1):
                cmd = [
                    sys.executable,
                    "-m",
                    "src.v2.benchmark_stage3_worker",
                    "--pipeline",
                    pipe,
                    "--threads",
                    str(thread_count),
                    "--cache-dir",
                    str(cache_dir),
                    "--stage1-dir",
                    str(ARTIFACTS_DIR),
                    "--stage2-dir",
                    str(STAGE2_ARTIFACTS),
                    "--stage3-dir",
                    str(STAGE3_ARTIFACTS),
                ]
                proc = subprocess.run(
                    cmd,
                    cwd=str(REPO_ROOT),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                payload = json.loads(proc.stdout.strip().splitlines()[-1])
                payload["run_index"] = run_idx
                raw_runs.append(payload)

    sizes = _artifact_sizes()
    summary_rows: list[dict[str, Any]] = []

    for pipe in PIPELINES:
        sub = [r for r in raw_runs if r["pipeline"] == pipe]
        init_m, init_s = _stats([r["init_ms"] for r in sub])
        p50_m, p50_s = _stats([r["single_latency_ms"]["p50_ms"] for r in sub])
        p95_m, p95_s = _stats([r["single_latency_ms"]["p95_ms"] for r in sub])
        p99_m, p99_s = _stats([r["single_latency_ms"]["p99_ms"] for r in sub])
        stps_m, stps_s = _stats([r["single_throughput_sps"] for r in sub])
        btps_m, btps_s = _stats([r["batch128_throughput_sps"] for r in sub])

        base_m, _ = _stats([r["memory_mb"]["baseline_parent_rss_mb"] for r in sub])
        sp_m, sp_s = _stats([r["memory_mb"]["steady_parent_rss_mb"] for r in sub])
        sc_m, sc_s = _stats([r["memory_mb"]["steady_child_rss_mb"] for r in sub])
        scomb_m, scomb_s = _stats([r["memory_mb"]["steady_combined_rss_mb"] for r in sub])
        pcomb_m, pcomb_s = _stats([r["memory_mb"]["sampled_peak_combined_rss_mb"] for r in sub])

        sz = sizes[pipe]
        summary_rows.append(
            {
                "pipeline": pipe,
                "runs": len(sub),
                "init_ms_mean": init_m,
                "init_ms_std": init_s,
                "single_p50_ms_mean": p50_m,
                "single_p50_ms_std": p50_s,
                "single_p95_ms_mean": p95_m,
                "single_p95_ms_std": p95_s,
                "single_p99_ms_mean": p99_m,
                "single_p99_ms_std": p99_s,
                "single_throughput_sps_mean": stps_m,
                "single_throughput_sps_std": stps_s,
                "batch128_throughput_sps_mean": btps_m,
                "batch128_throughput_sps_std": btps_s,
                "baseline_parent_rss_mb_mean": base_m,
                "steady_parent_rss_mb_mean": sp_m,
                "steady_parent_rss_mb_std": sp_s,
                "steady_child_rss_mb_mean": sc_m,
                "steady_child_rss_mb_std": sc_s,
                "steady_combined_rss_mb_mean": scomb_m,
                "steady_combined_rss_mb_std": scomb_s,
                "sampled_peak_combined_rss_mb_mean": pcomb_m,
                "sampled_peak_combined_rss_mb_std": pcomb_s,
                "model_bytes": sz["model_bytes"],
                "preprocessing_bytes": sz["preprocessing_bytes"],
                "auxiliary_bytes": sz["auxiliary_bytes"],
                "total_bundle_bytes": sz["total_bundle_bytes"],
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(reports_dir / "edge_preprocessing_benchmark.csv", index=False)
    _plot_comparison(summary_df, reports_dir)

    report = {
        "methodology": {
            "os": platform.platform(),
            "processor": platform.processor(),
            "threads": thread_count,
            "independent_runs": n_runs,
            "single_warmup": 100,
            "single_reps": 1000,
            "batch_reps": 200,
            "hybrid_stream_128_reps": 10,
            "memory_sampling_interval_ms": 2.0,
            "note": (
                "Hybrid diagnostic benchmark accounts for BOTH parent (.venv-v2) and "
                "persistent anomaly bridge child (.venv) RSS. Sub-2 ms peaks may be missed."
            ),
        },
        "summary": summary_rows,
        "raw_runs": raw_runs,
    }
    (reports_dir / "edge_preprocessing_benchmark.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    res = run_stage3_benchmarks()
    df = pd.DataFrame(res["summary"])
    cols = [
        "pipeline",
        "single_p50_ms_mean",
        "single_p95_ms_mean",
        "single_p99_ms_mean",
        "single_throughput_sps_mean",
        "steady_parent_rss_mb_mean",
        "steady_child_rss_mb_mean",
        "sampled_peak_combined_rss_mb_mean",
        "total_bundle_bytes",
    ]
    print("=== Stage 3 Edge & Hybrid Pipeline Benchmark Summary ===")
    print(df[cols].round(4).to_string(index=False))
