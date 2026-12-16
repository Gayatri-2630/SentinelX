"""In-container / host benchmark probe using only stdlib, NumPy, and ONNX Runtime."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.v2.edge_cli import DEFAULT_CHECKSUMS_PATH, DEFAULT_ONNX_PATH, DEFAULT_PREPROC_PATH, verify_artifact_checksums
from src.v2.edge_runtime import EdgeOnnxRulPredictor


def _read_proc_self_status() -> dict[str, Any]:
    """Read Linux /proc/self/status RSS, HWM, and thread count without psutil."""
    proc_status = Path("/proc/self/status")
    if not proc_status.exists():
        return {"supported": False}

    vm_rss_kib = None
    vm_hwm_kib = None
    rss_anon_kib = None
    rss_file_kib = None
    threads = None
    uid_line = None
    for line in proc_status.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmRSS:"):
            vm_rss_kib = int(line.split()[1])
        elif line.startswith("VmHWM:"):
            vm_hwm_kib = int(line.split()[1])
        elif line.startswith("RssAnon:"):
            rss_anon_kib = int(line.split()[1])
        elif line.startswith("RssFile:"):
            rss_file_kib = int(line.split()[1])
        elif line.startswith("Threads:"):
            threads = int(line.split()[1])
        elif line.startswith("Uid:"):
            uid_line = line.split(":", 1)[1].strip()
    return {
        "supported": True,
        "vm_rss_mib": (vm_rss_kib / 1024.0) if vm_rss_kib is not None else None,
        "vm_hwm_mib": (vm_hwm_kib / 1024.0) if vm_hwm_kib is not None else None,
        "rss_anon_mib": (rss_anon_kib / 1024.0) if rss_anon_kib is not None else None,
        "rss_file_mib": (rss_file_kib / 1024.0) if rss_file_kib is not None else None,
        "threads": threads,
        "uid_line": uid_line,
    }


def _read_cgroup_v2_limits() -> dict[str, Any]:
    """Read Linux cgroup v2 CPU and memory limits/usage if available."""
    cg = Path("/sys/fs/cgroup")
    if not (cg / "memory.current").exists():
        return {"supported": False}

    def _read_opt(name: str) -> str | None:
        p = cg / name
        return p.read_text(encoding="utf-8").strip() if p.exists() else None

    mem_cur = _read_opt("memory.current")
    mem_peak = _read_opt("memory.peak")
    mem_max = _read_opt("memory.max")
    cpu_max = _read_opt("cpu.max")
    cpu_stat = _read_opt("cpu.stat")

    effective_cpus: float | None = None
    if cpu_max:
        parts = cpu_max.split()
        if len(parts) == 2 and parts[0] != "max":
            effective_cpus = float(parts[0]) / float(parts[1])

    mem_max_bytes: int | None = None
    if mem_max and mem_max != "max":
        mem_max_bytes = int(mem_max)

    cpu_stat_map: dict[str, int] = {}
    if cpu_stat:
        for line in cpu_stat.splitlines():
            k, v = line.split()
            cpu_stat_map[k] = int(v)

    mem_stat = _read_opt("memory.stat")
    mem_stat_map: dict[str, int] = {}
    if mem_stat:
        for line in mem_stat.splitlines():
            k, v = line.split()
            mem_stat_map[k] = int(v)

    return {
        "supported": True,
        "cpu_max_raw": cpu_max,
        "effective_cpu_quota": effective_cpus,
        "memory_max_raw": mem_max,
        "memory_max_mib": (mem_max_bytes / (1024.0 * 1024.0)) if mem_max_bytes else None,
        "memory_current_mib": (int(mem_cur) / (1024.0 * 1024.0)) if mem_cur else None,
        "memory_peak_mib": (int(mem_peak) / (1024.0 * 1024.0)) if mem_peak else None,
        "memory_anon_mib": (mem_stat_map["anon"] / (1024.0 * 1024.0)) if "anon" in mem_stat_map else None,
        "memory_file_mib": (mem_stat_map["file"] / (1024.0 * 1024.0)) if "file" in mem_stat_map else None,
        "memory_kernel_mib": (mem_stat_map["kernel"] / (1024.0 * 1024.0)) if "kernel" in mem_stat_map else None,
        "cpu_stat": cpu_stat_map,
    }


def _summarize_ns(samples_ns: list[int]) -> dict[str, float]:
    arr = np.asarray(samples_ns, dtype=np.float64) / 1e6
    return {
        "min_ms": float(np.min(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(np.mean(arr)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 4A Edge Container Benchmark Probe")
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--single-warmup", type=int, default=100)
    parser.add_argument("--single-reps", type=int, default=1000)
    parser.add_argument("--batch-warmup", type=int, default=20)
    parser.add_argument("--batch-reps", type=int, default=200)
    args = parser.parse_args()

    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = fixture["records"]
    if len(records) != 128:
        raise ValueError(f"Expected 128 records in fixture, got {len(records)}")

    baseline_proc = _read_proc_self_status()
    checksums = verify_artifact_checksums(DEFAULT_CHECKSUMS_PATH)

    t_init0 = time.perf_counter_ns()
    predictor = EdgeOnnxRulPredictor(
        onnx_path=DEFAULT_ONNX_PATH,
        edge_preprocessor_path=DEFAULT_PREPROC_PATH,
        model_format="onnx_fp32_edge",
        intra_op_num_threads=args.threads,
        inter_op_num_threads=1,
        clip_negative_rul=True,
    )
    init_ms = (time.perf_counter_ns() - t_init0) / 1e6
    post_init_proc = _read_proc_self_status()

    # Verify heavy packages are NOT loaded.
    heavy_loaded = [
        mod
        for mod in ("pandas", "sklearn", "torch", "joblib", "lightgbm")
        if mod in sys.modules
    ]
    assert not heavy_loaded, f"Heavy modules unexpectedly loaded: {heavy_loaded}"

    # Pre-scale arrays for model-only measurements and parity verification.
    scaled_batch = predictor.preprocessor.transform_batch(records)
    scaled_rows = [np.ascontiguousarray(scaled_batch[i : i + 1]) for i in range(len(records))]
    session = predictor.session
    in_name = predictor.input_name
    out_name = predictor.output_name

    # 1. Model-only single-reading latency (batch=1)
    for _ in range(args.single_warmup):
        _ = session.run([out_name], {in_name: scaled_rows[0]})
    mo_single_ns: list[int] = []
    for idx in range(args.single_reps):
        x1 = scaled_rows[idx % len(scaled_rows)]
        t0 = time.perf_counter_ns()
        _ = session.run([out_name], {in_name: x1})
        mo_single_ns.append(time.perf_counter_ns() - t0)

    # 2. End-to-end single-reading latency (batch=1)
    for _ in range(args.single_warmup):
        _ = predictor.predict_one(records[0])
    e2e_single_ns: list[int] = []
    for idx in range(args.single_reps):
        rec = records[idx % len(records)]
        t0 = time.perf_counter_ns()
        _ = predictor.predict_one(rec)
        e2e_single_ns.append(time.perf_counter_ns() - t0)

    # 3. Model-only batch-128 latency & throughput
    for _ in range(args.batch_warmup):
        _ = session.run([out_name], {in_name: scaled_batch})
    mo_batch_ns: list[int] = []
    for _ in range(args.batch_reps):
        t0 = time.perf_counter_ns()
        _ = session.run([out_name], {in_name: scaled_batch})
        mo_batch_ns.append(time.perf_counter_ns() - t0)

    # 4. End-to-end batch-128 latency & throughput
    for _ in range(args.batch_warmup):
        _ = predictor.predict_batch(records)
    e2e_batch_ns: list[int] = []
    batch_out = None
    for _ in range(args.batch_reps):
        t0 = time.perf_counter_ns()
        batch_out = predictor.predict_batch(records)
        e2e_batch_ns.append(time.perf_counter_ns() - t0)

    assert batch_out is not None
    steady_proc = _read_proc_self_status()
    cgroup_info = _read_cgroup_v2_limits()

    mo_single_stats = _summarize_ns(mo_single_ns)
    e2e_single_stats = _summarize_ns(e2e_single_ns)
    mo_batch_stats = _summarize_ns(mo_batch_ns)
    e2e_batch_stats = _summarize_ns(e2e_batch_ns)

    scaled_sha256 = hashlib.sha256(scaled_batch.tobytes()).hexdigest()

    payload = {
        "os": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "uid": os.getuid() if hasattr(os, "getuid") else None,
        "threads": {
            "intra_op_num_threads": predictor.intra_op_num_threads,
            "inter_op_num_threads": predictor.inter_op_num_threads,
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
            "proc_threads": steady_proc.get("threads"),
        },
        "heavy_modules_loaded": heavy_loaded,
        "checksums_verified": True,
        "checksums": checksums,
        "init_ms": init_ms,
        "model_only_single_ms": mo_single_stats,
        "model_only_single_throughput_sps": float(1000.0 / mo_single_stats["mean_ms"]),
        "end_to_end_single_ms": e2e_single_stats,
        "end_to_end_single_throughput_sps": float(1000.0 / e2e_single_stats["mean_ms"]),
        "model_only_batch128_ms": mo_batch_stats,
        "model_only_batch128_throughput_sps": float(128.0 / (mo_batch_stats["mean_ms"] / 1000.0)),
        "end_to_end_batch128_ms": e2e_batch_stats,
        "end_to_end_batch128_throughput_sps": float(128.0 / (e2e_batch_stats["mean_ms"] / 1000.0)),
        "proc_status": {
            "baseline": baseline_proc,
            "post_init": post_init_proc,
            "steady": steady_proc,
        },
        "cgroup_v2": cgroup_info,
        "parity_payload": {
            "scaled_shape": list(scaled_batch.shape),
            "scaled_bytes_sha256": scaled_sha256,
            "scaled_first5_rows": scaled_batch[:5].tolist(),
            "raw_predictions_cycles": batch_out.raw_predictions_cycles,
            "predictions_rul_cycles": batch_out.predictions_rul_cycles,
        },
    }
    sys.stdout.write(json.dumps(payload) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
