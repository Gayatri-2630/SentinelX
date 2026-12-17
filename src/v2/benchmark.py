"""Multi-run isolated inference benchmarking and chart generation for Stage 2."""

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
from src.v2.export_onnx import get_onnx_artifact_breakdown  # noqa: E402
from src.v2.features import Stage1Preprocessor  # noqa: E402


STAGE2_ARTIFACTS_DIR = REPO_ROOT / "models" / "v2" / "stage2"
STAGE2_REPORTS_DIR = REPO_ROOT / "reports" / "v2" / "stage2"

RUNTIMES = (
    "lightgbm",
    "pytorch_fp32",
    "onnx_fp32",
    "onnx_int8_dynamic",
    "onnx_int8_static_qdq",
)
MODES = ("model_only", "end_to_end")
NUM_INDEPENDENT_RUNS = 3


def _mean_std_minmax(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _artifact_sizes(
    runtime: str,
    stage1_dir: Path,
    stage2_dir: Path,
) -> tuple[int, int]:
    preproc_bytes = (stage1_dir / "preprocessing.joblib").stat().st_size
    if runtime == "lightgbm":
        model_bytes = (stage1_dir / "lightgbm" / "model.joblib").stat().st_size
    elif runtime == "pytorch_fp32":
        model_bytes = (stage1_dir / "mlp" / "weights.pt").stat().st_size
    elif runtime == "onnx_fp32":
        model_bytes = get_onnx_artifact_breakdown(stage2_dir / "mlp_fp32.onnx")[
            "total_model_bytes"
        ]
    elif runtime == "onnx_int8_dynamic":
        model_bytes = get_onnx_artifact_breakdown(stage2_dir / "mlp_int8_dynamic.onnx")[
            "total_model_bytes"
        ]
    elif runtime == "onnx_int8_static_qdq":
        model_bytes = get_onnx_artifact_breakdown(stage2_dir / "mlp_int8_static_qdq.onnx")[
            "total_model_bytes"
        ]
    else:
        raise ValueError(f"Unknown runtime: {runtime}")
    return model_bytes, preproc_bytes


def _generate_charts(
    summary_df: pd.DataFrame,
    reports_dir: Path,
    exact_fp32_mae: float,
    exact_fp32_rmse: float,
) -> None:
    model_only = summary_df[summary_df["mode"] == "model_only"].copy()
    end_to_end = summary_df[summary_df["mode"] == "end_to_end"].copy()

    labels = model_only["runtime"].tolist()
    x = np.arange(len(labels))

    # 1. Accuracy comparison chart (MAE & RMSE + pre-registered budget lines)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].bar(x, model_only["mae_cycles"], color="#2b6cb0")
    axes[0].axhline(
        exact_fp32_mae + 0.50,
        color="#c53030",
        linestyle="--",
        linewidth=1.5,
        label=f"Eligibility Limit ({exact_fp32_mae + 0.50:.2f})",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0].set_ylabel("Validation MAE (cycles)")
    axes[0].set_title("Validation MAE (4,070 Rows)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(x, model_only["rmse_cycles"], color="#2f855a")
    axes[1].axhline(
        exact_fp32_rmse + 0.75,
        color="#c53030",
        linestyle="--",
        linewidth=1.5,
        label=f"Eligibility Limit ({exact_fp32_rmse + 0.75:.2f})",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha="right")
    axes[1].set_ylabel("Validation RMSE (cycles)")
    axes[1].set_title("Validation RMSE (4,070 Rows)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("SentinelX 2.0 Stage 2 — Accuracy Comparison (Validation Set)")
    plt.tight_layout()
    plt.savefig(reports_dir / "accuracy_comparison.png", dpi=150)
    plt.close(fig)

    # 2. Latency comparison chart (model-only vs end-to-end single-reading p50 & p95)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    width = 0.35

    axes[0].bar(
        x - width / 2,
        model_only["single_p50_ms_mean"],
        width,
        yerr=model_only["single_p50_ms_std"],
        capsize=3,
        label="p50 (median)",
        color="#3182ce",
    )
    axes[0].bar(
        x + width / 2,
        model_only["single_p95_ms_mean"],
        width,
        yerr=model_only["single_p95_ms_std"],
        capsize=3,
        label="p95",
        color="#dd6b20",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].set_title("Model-Only Single-Reading Latency")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(
        x - width / 2,
        end_to_end["single_p50_ms_mean"],
        width,
        yerr=end_to_end["single_p50_ms_std"],
        capsize=3,
        label="p50 (median)",
        color="#3182ce",
    )
    axes[1].bar(
        x + width / 2,
        end_to_end["single_p95_ms_mean"],
        width,
        yerr=end_to_end["single_p95_ms_std"],
        capsize=3,
        label="p95",
        color="#dd6b20",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha="right")
    axes[1].set_ylabel("Latency (ms)")
    axes[1].set_title("End-to-End Single-Reading Latency (Incl. Preprocessing)")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("SentinelX 2.0 Stage 2 — Single-Reading Latency (3 Independent Runs, Mean ± SD)")
    plt.tight_layout()
    plt.savefig(reports_dir / "latency_comparison.png", dpi=150)
    plt.close(fig)

    # 3. Memory and serialized model size comparison chart
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    model_kb = model_only["model_artifact_bytes"].to_numpy() / 1024.0
    preproc_kb = model_only["preprocessing_artifact_bytes"].to_numpy() / 1024.0

    axes[0].bar(x, model_kb, label="Model Artifact (KB)", color="#4c51bf")
    axes[0].bar(x, preproc_kb, bottom=model_kb, label="Preprocessing Artifact (KB)", color="#a0aec0")
    axes[0].set_yscale("log")
    axes[0].set_ylim(bottom=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0].set_ylabel("Serialized Size (KB, log scale)")
    axes[0].set_title("Serialized Artifact & Bundle Size (On Disk)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(
        x - width / 2,
        end_to_end["total_process_rss_mb_mean"],
        width,
        yerr=end_to_end["total_process_rss_mb_std"],
        capsize=3,
        label="Total Process RSS (MB)",
        color="#2c7a7b",
    )
    axes[1].bar(
        x + width / 2,
        end_to_end["sampled_peak_rss_mb_mean"],
        width,
        yerr=end_to_end["sampled_peak_rss_mb_std"],
        capsize=3,
        label="Sampled Peak RSS (MB, 2 ms poll)",
        color="#d69e2e",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=20, ha="right")
    axes[1].set_ylabel("Runtime Memory (MB)")
    axes[1].set_title("Isolated End-to-End Runtime RSS Memory")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("SentinelX 2.0 Stage 2 — Disk Footprint vs. Isolated Runtime Memory")
    plt.tight_layout()
    plt.savefig(reports_dir / "memory_and_size_comparison.png", dpi=150)
    plt.close(fig)


def run_stage2_benchmarks(
    stage1_dir: Path = ARTIFACTS_DIR,
    stage2_dir: Path = STAGE2_ARTIFACTS_DIR,
    reports_dir: Path = STAGE2_REPORTS_DIR,
    n_runs: int = NUM_INDEPENDENT_RUNS,
    threads: int | None = None,
) -> dict[str, Any]:
    """Execute multi-run isolated benchmarks across all Stage 2 candidate runtimes."""
    cfg = Stage1Config()
    thread_count = threads or cfg.cpu_threads
    reports_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_split_manifest(stage1_dir / "split_manifest.json")
    preprocessor = Stage1Preprocessor.load(stage1_dir / "preprocessing.joblib")
    val_units = set(manifest["val_units"])

    df = load_fd001_training()
    val_df = (
        df[df["unit"].isin(val_units)]
        .sort_values(["unit", "cycle"])
        .reset_index(drop=True)
    )

    x_val_scaled = preprocessor.transform_tabular(val_df)
    x_val_unscaled = preprocessor.transform_unscaled(val_df)
    y_val = val_df["RUL"].to_numpy(dtype=np.float32)

    quant_cfg = json.loads((stage2_dir / "quantization_config.json").read_text(encoding="utf-8"))
    active_runtimes = ["lightgbm", "pytorch_fp32", "onnx_fp32"]
    if quant_cfg.get("dynamic_int8", {}).get("supported"):
        active_runtimes.append("onnx_int8_dynamic")
    if quant_cfg.get("static_qdq_int8", {}).get("supported"):
        active_runtimes.append("onnx_int8_static_qdq")

    worker_env = os.environ.copy()
    worker_env["OMP_NUM_THREADS"] = str(thread_count)
    worker_env["MKL_NUM_THREADS"] = str(thread_count)
    worker_env["OPENBLAS_NUM_THREADS"] = str(thread_count)
    worker_env["NUMEXPR_NUM_THREADS"] = str(thread_count)

    raw_runs: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as cache_tmp:
        cache_dir = Path(cache_tmp)
        np.save(cache_dir / "x_val_scaled.npy", x_val_scaled)
        np.save(cache_dir / "x_val_unscaled.npy", x_val_unscaled)
        np.save(cache_dir / "y_val.npy", y_val)
        val_df.to_pickle(cache_dir / "val_df.pkl")

        for mode in MODES:
            for runtime in active_runtimes:
                for run_idx in range(1, n_runs + 1):
                    cmd = [
                        sys.executable,
                        "-m",
                        "src.v2.benchmark_worker",
                        "--runtime",
                        runtime,
                        "--mode",
                        mode,
                        "--threads",
                        str(thread_count),
                        "--cache-dir",
                        str(cache_dir),
                        "--stage1-dir",
                        str(stage1_dir),
                        "--stage2-dir",
                        str(stage2_dir),
                    ]
                    proc = subprocess.run(
                        cmd,
                        cwd=str(REPO_ROOT),
                        env=worker_env,
                        capture_output=True,
                        text=True,
                        check=True,
                    )
                    run_payload = json.loads(proc.stdout.strip().splitlines()[-1])
                    run_payload["run_index"] = run_idx
                    raw_runs.append(run_payload)

    # Extract exact PyTorch FP32 reference metrics for delta calculations.
    pt_runs = [
        r for r in raw_runs if r["runtime"] == "pytorch_fp32" and r["mode"] == "model_only"
    ]
    exact_fp32_mae = float(pt_runs[0]["mae_cycles"])
    exact_fp32_rmse = float(pt_runs[0]["rmse_cycles"])
    pt_bundle_bytes = sum(_artifact_sizes("pytorch_fp32", stage1_dir, stage2_dir))
    onnx_fp32_model_bytes, _ = _artifact_sizes("onnx_fp32", stage1_dir, stage2_dir)

    summary_rows: list[dict[str, Any]] = []
    for mode in MODES:
        for runtime in active_runtimes:
            subset = [
                r for r in raw_runs if r["runtime"] == runtime and r["mode"] == mode
            ]
            mae = float(subset[0]["mae_cycles"])
            rmse = float(subset[0]["rmse_cycles"])

            model_bytes, preproc_bytes = _artifact_sizes(runtime, stage1_dir, stage2_dir)
            total_bundle_bytes = model_bytes + preproc_bytes

            init_p50 = _mean_std_minmax([r["init_ms"]["p50_ms"] for r in subset])
            s_min = _mean_std_minmax([r["single_latency_ms"]["min_ms"] for r in subset])
            s_p50 = _mean_std_minmax([r["single_latency_ms"]["p50_ms"] for r in subset])
            s_p95 = _mean_std_minmax([r["single_latency_ms"]["p95_ms"] for r in subset])
            s_p99 = _mean_std_minmax([r["single_latency_ms"]["p99_ms"] for r in subset])
            b128_p50 = _mean_std_minmax([r["batch128_latency_ms"]["p50_ms"] for r in subset])
            b128_tps = _mean_std_minmax([r["batch128_throughput_sps"] for r in subset])
            full_tps = _mean_std_minmax([r["full_val_throughput_sps"] for r in subset])

            base_rss = _mean_std_minmax([r["memory_mb"]["baseline_rss_mb"] for r in subset])
            total_rss = _mean_std_minmax([r["memory_mb"]["total_process_rss_mb"] for r in subset])
            inc_rss = _mean_std_minmax([r["memory_mb"]["incremental_rss_mb"] for r in subset])
            peak_rss = _mean_std_minmax([r["memory_mb"]["sampled_peak_rss_mb"] for r in subset])
            inc_peak = _mean_std_minmax([r["memory_mb"]["incremental_peak_rss_mb"] for r in subset])

            mae_delta = mae - exact_fp32_mae
            rmse_delta = rmse - exact_fp32_rmse

            summary_rows.append(
                {
                    "runtime": runtime,
                    "mode": mode,
                    "runs": len(subset),
                    "mae_cycles": mae,
                    "rmse_cycles": rmse,
                    "mae_delta_vs_pt_fp32": mae_delta,
                    "mae_pct_vs_pt_fp32": (mae_delta / exact_fp32_mae) * 100.0,
                    "rmse_delta_vs_pt_fp32": rmse_delta,
                    "rmse_pct_vs_pt_fp32": (rmse_delta / exact_fp32_rmse) * 100.0,
                    "model_artifact_bytes": model_bytes,
                    "preprocessing_artifact_bytes": preproc_bytes,
                    "total_bundle_bytes": total_bundle_bytes,
                    "bundle_reduction_pct_vs_pt_fp32": (
                        (pt_bundle_bytes - total_bundle_bytes) / pt_bundle_bytes * 100.0
                    ),
                    "model_reduction_pct_vs_onnx_fp32": (
                        (onnx_fp32_model_bytes - model_bytes) / onnx_fp32_model_bytes * 100.0
                        if runtime.startswith("onnx_")
                        else None
                    ),
                    "init_p50_ms_mean": init_p50["mean"],
                    "init_p50_ms_std": init_p50["std"],
                    "single_min_ms_mean": s_min["mean"],
                    "single_p50_ms_mean": s_p50["mean"],
                    "single_p50_ms_std": s_p50["std"],
                    "single_p95_ms_mean": s_p95["mean"],
                    "single_p95_ms_std": s_p95["std"],
                    "single_p95_ms_min": s_p95["min"],
                    "single_p95_ms_max": s_p95["max"],
                    "single_p99_ms_mean": s_p99["mean"],
                    "single_p99_ms_std": s_p99["std"],
                    "batch128_p50_ms_mean": b128_p50["mean"],
                    "batch128_throughput_sps_mean": b128_tps["mean"],
                    "batch128_throughput_sps_std": b128_tps["std"],
                    "full_val_throughput_sps_mean": full_tps["mean"],
                    "full_val_throughput_sps_std": full_tps["std"],
                    "baseline_rss_mb_mean": base_rss["mean"],
                    "total_process_rss_mb_mean": total_rss["mean"],
                    "total_process_rss_mb_std": total_rss["std"],
                    "incremental_rss_mb_mean": inc_rss["mean"],
                    "incremental_rss_mb_std": inc_rss["std"],
                    "sampled_peak_rss_mb_mean": peak_rss["mean"],
                    "sampled_peak_rss_mb_std": peak_rss["std"],
                    "incremental_peak_rss_mb_mean": inc_peak["mean"],
                    "incremental_peak_rss_mb_std": inc_peak["std"],
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(reports_dir / "benchmark_results.csv", index=False)

    _generate_charts(summary_df, reports_dir, exact_fp32_mae, exact_fp32_rmse)

    full_report = {
        "methodology": {
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "processor": platform.processor(),
            "cpu_count_logical": os.cpu_count(),
            "intra_op_num_threads": thread_count,
            "inter_op_num_threads": 1,
            "omp_num_threads": thread_count,
            "independent_runs_per_config": n_runs,
            "single_warmup": 100,
            "single_reps": 1000,
            "batch128_warmup": 20,
            "batch128_reps": 200,
            "full_val_rows": int(len(val_df)),
            "full_val_warmup": 5,
            "full_val_reps": 30,
            "init_reps": 10,
            "memory_sampling_interval_ms": 2.0,
            "memory_limitation_note": (
                "RSS is sampled every 2 ms from a background psutil thread; "
                "transient sub-2 ms allocation spikes may be missed."
            ),
        },
        "exact_pytorch_fp32_validation": {
            "mae_cycles": exact_fp32_mae,
            "rmse_cycles": exact_fp32_rmse,
        },
        "summary": summary_rows,
        "raw_runs": raw_runs,
    }
    (reports_dir / "benchmark_results.json").write_text(
        json.dumps(full_report, indent=2),
        encoding="utf-8",
    )
    return full_report


if __name__ == "__main__":
    report = run_stage2_benchmarks()
    df = pd.DataFrame(report["summary"])
    cols = [
        "mode",
        "runtime",
        "mae_cycles",
        "rmse_cycles",
        "single_p50_ms_mean",
        "single_p95_ms_mean",
        "single_p95_ms_std",
        "batch128_throughput_sps_mean",
        "baseline_rss_mb_mean",
        "incremental_rss_mb_mean",
        "sampled_peak_rss_mb_mean",
        "total_bundle_bytes",
    ]
    print("=== Stage 2 Multi-Run Isolated Benchmark Summary ===")
    print(df[cols].round(4).to_string(index=False))
