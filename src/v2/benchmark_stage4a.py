"""Host orchestrator for Stage 4A Docker edge parity and resource-constrained benchmarks."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.v2.config import REPO_ROOT  # noqa: E402
from src.v2.edge_preprocessing import (  # noqa: E402
    PREPROC_PARITY_ATOL,
    PREPROC_PARITY_RTOL,
    PRED_PARITY_ATOL,
    PRED_PARITY_RTOL,
)


STAGE4A_REPORTS = REPO_ROOT / "reports" / "v2" / "stage4a"
STAGE4A_ARTIFACTS = REPO_ROOT / "models" / "v2" / "stage4a"
IMAGE_TAG = "sentinelx-edge:stage4a"
BASE_IMAGE = "python:3.12-slim"
NUM_RUNS = 3

CONTAINER_CONFIGS: list[dict[str, Any]] = [
    {
        "name": "linux_unrestricted",
        "label": "Linux Container (Unrestricted)",
        "docker_flags": [],
    },
    {
        "name": "linux_1cpu_256m",
        "label": "Linux Container (1 CPU, 256 MiB)",
        "docker_flags": ["--cpus=1.0", "--memory=256m", "--memory-swap=256m"],
    },
    {
        "name": "linux_0_5cpu_128m",
        "label": "Linux Container (0.5 CPU, 128 MiB)",
        "docker_flags": ["--cpus=0.5", "--memory=128m", "--memory-swap=128m"],
    },
]


def _run_cmd(args: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=check,
    )


def _mean_std(vals: list[float]) -> tuple[float | None, float | None]:
    clean = [v for v in vals if v is not None]
    if not clean:
        return None, None
    arr = np.asarray(clean, dtype=np.float64)
    return float(np.mean(arr)), (float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0)


def collect_docker_environment(reports_dir: Path = STAGE4A_REPORTS) -> dict[str, Any]:
    """Capture Docker daemon info, base digest, image metadata, and installed packages."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    info_raw = _run_cmd(["docker", "info", "--format", "{{json .}}"]).stdout.strip()
    docker_info = json.loads(info_raw)

    base_inspect = json.loads(
        _run_cmd(["docker", "image", "inspect", BASE_IMAGE]).stdout
    )[0]
    edge_inspect = json.loads(
        _run_cmd(["docker", "image", "inspect", IMAGE_TAG]).stdout
    )[0]

    pip_freeze_proc = _run_cmd(
        [
            "docker",
            "run",
            "--rm",
            "--read-only",
            "--network=none",
            "--entrypoint",
            "python",
            IMAGE_TAG,
            "-m",
            "pip",
            "freeze",
        ]
    )
    installed_packages = [
        line.strip() for line in pip_freeze_proc.stdout.splitlines() if line.strip()
    ]

    verify_proc = _run_cmd(
        ["docker", "run", "--rm", "--read-only", "--network=none", IMAGE_TAG, "verify"]
    )
    verify_json = json.loads(verify_proc.stdout.strip().splitlines()[-1])

    env_payload = {
        "docker_daemon": {
            "server_version": docker_info.get("ServerVersion"),
            "os_type": docker_info.get("OSType"),
            "architecture": docker_info.get("Architecture"),
            "ncpu": docker_info.get("NCPU"),
            "mem_total_bytes": docker_info.get("MemTotal"),
            "cgroup_driver": docker_info.get("CgroupDriver"),
            "cgroup_version": docker_info.get("CgroupVersion"),
        },
        "base_image": {
            "tag": BASE_IMAGE,
            "id": base_inspect.get("Id"),
            "repo_digests": base_inspect.get("RepoDigests"),
        },
        "edge_image": {
            "tag": IMAGE_TAG,
            "id": edge_inspect.get("Id"),
            "size_bytes": edge_inspect.get("Size"),
            "size_mib": round(float(edge_inspect.get("Size", 0)) / (1024.0 * 1024.0), 2),
            "size_mb_si": round(float(edge_inspect.get("Size", 0)) / 1_000_000.0, 2),
            "os": edge_inspect.get("Os"),
            "architecture": edge_inspect.get("Architecture"),
            "user": edge_inspect.get("Config", {}).get("User"),
            "env": edge_inspect.get("Config", {}).get("Env"),
            "installed_packages": installed_packages,
        },
        "in_container_verify": verify_json,
    }
    (reports_dir / "docker_environment.json").write_text(
        json.dumps(env_payload, indent=2),
        encoding="utf-8",
    )
    return env_payload


def _run_windows_host_probe(fixture_path: Path) -> dict[str, Any]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"

    t0 = time.perf_counter_ns()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.v2.container_bench_probe",
            "--fixture",
            str(fixture_path),
            "--threads",
            "1",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    wall_ms = (time.perf_counter_ns() - t0) / 1e6
    probe = json.loads(proc.stdout.strip().splitlines()[-1])
    return {
        "config": "windows_host_reference",
        "succeeded": True,
        "exit_code": 0,
        "oom_killed": False,
        "cold_startup_ms": wall_ms,
        "probe": probe,
    }


def _run_container_config_once(
    config: dict[str, Any],
    fixture_path: Path,
    run_idx: int,
) -> dict[str, Any]:
    flags = list(config["docker_flags"])
    suffix = uuid.uuid4().hex[:8]
    startup_cname = f"sx-s4a-start-{config['name']}-r{run_idx}-{suffix}"
    bench_cname = f"sx-s4a-bench-{config['name']}-r{run_idx}-{suffix}"

    # 1. Measure cold container startup (verify command) and preserve container for inspect.
    startup_cmd = [
        "docker",
        "run",
        "--name",
        startup_cname,
        "--read-only",
        "--network=none",
        *flags,
        IMAGE_TAG,
        "verify",
    ]
    ts0 = time.perf_counter_ns()
    st_proc = _run_cmd(startup_cmd, check=False)
    cold_startup_ms = (time.perf_counter_ns() - ts0) / 1e6

    st_inspect = json.loads(_run_cmd(["docker", "inspect", startup_cname]).stdout)[0]
    st_state = st_inspect.get("State", {})
    _run_cmd(["docker", "rm", "-f", startup_cname], check=False)

    if st_proc.returncode != 0 or st_state.get("OOMKilled"):
        return {
            "config": config["name"],
            "label": config["label"],
            "run_index": run_idx,
            "phase_failed": "cold_startup_verify",
            "succeeded": False,
            "exit_code": st_state.get("ExitCode", st_proc.returncode),
            "oom_killed": bool(st_state.get("OOMKilled", False)),
            "error": st_state.get("Error") or st_proc.stderr.strip(),
            "cold_startup_ms": cold_startup_ms,
            "host_config": {
                "nano_cpus": st_inspect.get("HostConfig", {}).get("NanoCpus"),
                "memory": st_inspect.get("HostConfig", {}).get("Memory"),
                "memory_swap": st_inspect.get("HostConfig", {}).get("MemorySwap"),
            },
            "probe": None,
        }

    # 2. Run benchmark probe inside resource-constrained read-only container; inspect before rm.
    mount_spec = f"{fixture_path.resolve()}:/fixture/dev_replay_fixture.json:ro"
    bench_cmd = [
        "docker",
        "run",
        "--name",
        bench_cname,
        "--read-only",
        "--network=none",
        "-v",
        mount_spec,
        *flags,
        "--entrypoint",
        "python",
        IMAGE_TAG,
        "-m",
        "src.v2.container_bench_probe",
        "--fixture",
        "/fixture/dev_replay_fixture.json",
        "--threads",
        "1",
    ]
    b_proc = _run_cmd(bench_cmd, check=False)
    b_inspect = json.loads(_run_cmd(["docker", "inspect", bench_cname]).stdout)[0]
    b_state = b_inspect.get("State", {})
    b_host_cfg = b_inspect.get("HostConfig", {})
    _run_cmd(["docker", "rm", "-f", bench_cname], check=False)

    exit_code = int(b_state.get("ExitCode", b_proc.returncode))
    oom_killed = bool(b_state.get("OOMKilled", False))

    if exit_code != 0 or oom_killed:
        return {
            "config": config["name"],
            "label": config["label"],
            "run_index": run_idx,
            "phase_failed": "benchmark_probe",
            "succeeded": False,
            "exit_code": exit_code,
            "oom_killed": oom_killed,
            "error": b_state.get("Error") or b_proc.stderr.strip(),
            "cold_startup_ms": cold_startup_ms,
            "host_config": {
                "nano_cpus": b_host_cfg.get("NanoCpus"),
                "memory": b_host_cfg.get("Memory"),
                "memory_swap": b_host_cfg.get("MemorySwap"),
            },
            "probe": None,
        }

    probe_json = json.loads(b_proc.stdout.strip().splitlines()[-1])
    return {
        "config": config["name"],
        "label": config["label"],
        "run_index": run_idx,
        "succeeded": True,
        "exit_code": exit_code,
        "oom_killed": oom_killed,
        "cold_startup_ms": cold_startup_ms,
        "host_config": {
            "nano_cpus": b_host_cfg.get("NanoCpus"),
            "memory": b_host_cfg.get("Memory"),
            "memory_swap": b_host_cfg.get("MemorySwap"),
        },
        "probe": probe_json,
    }


def _generate_charts(
    summary_df: pd.DataFrame,
    image_size_bytes: int,
    bundle_size_bytes: int,
    reports_dir: Path,
) -> None:
    ok_df = summary_df[summary_df["succeeded_runs"] > 0].copy()
    labels = ok_df["config"].tolist()
    x = np.arange(len(labels))
    width = 0.35

    # Chart 1: Latency & Throughput
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(
        x - width / 2,
        ok_df["model_only_single_p50_ms_mean"],
        width,
        yerr=ok_df["model_only_single_p50_ms_std"],
        capsize=3,
        label="Model-Only p50",
        color="#3182ce",
    )
    axes[0].bar(
        x + width / 2,
        ok_df["end_to_end_single_p95_ms_mean"],
        width,
        yerr=ok_df["end_to_end_single_p95_ms_std"],
        capsize=3,
        label="End-to-End p95",
        color="#dd6b20",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=18, ha="right")
    axes[0].set_ylabel("Latency (ms)")
    axes[0].set_title("Single-Reading Latency (Threads=1, Mean ± SD)")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(
        x,
        ok_df["end_to_end_batch128_tps_mean"],
        yerr=ok_df["end_to_end_batch128_tps_std"],
        capsize=3,
        color="#2f855a",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=18, ha="right")
    axes[1].set_ylabel("Throughput (samples/sec)")
    axes[1].set_title("End-to-End Batch-128 Throughput")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("SentinelX 2.0 Stage 4A — Linux Container Latency & Throughput")
    plt.tight_layout()
    plt.savefig(reports_dir / "latency_and_throughput_comparison.png", dpi=150)
    plt.close(fig)

    # Chart 2: Process RSS / Cgroup Memory & Image vs Model Bundle Size
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].bar(
        x - width / 2,
        ok_df["proc_vm_hwm_mib_mean"],
        width,
        yerr=ok_df["proc_vm_hwm_mib_std"],
        capsize=3,
        label="Process Peak RSS (VmHWM, MiB)",
        color="#2c7a7b",
    )
    cg_vals = ok_df["cgroup_memory_peak_mib_mean"].fillna(0.0)
    cg_stds = ok_df["cgroup_memory_peak_mib_std"].fillna(0.0)
    axes[0].bar(
        x + width / 2,
        cg_vals,
        width,
        yerr=cg_stds,
        capsize=3,
        label="Cgroup Peak Memory (MiB, warm cache)",
        color="#d69e2e",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=18, ha="right")
    axes[0].set_ylabel("Memory (MiB)")
    axes[0].set_title("Runtime Memory: Process VmHWM vs. Cgroup Peak")
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.25)

    fp_labels = ["Edge Model + Preproc Bundle", "Docker Image (sentinelx-edge:stage4a)"]
    fp_mib = [bundle_size_bytes / (1024.0 * 1024.0), image_size_bytes / (1024.0 * 1024.0)]
    image_mb_si = image_size_bytes / 1_000_000.0
    axes[1].bar(fp_labels, fp_mib, color=["#4c51bf", "#718096"])
    axes[1].set_yscale("log")
    axes[1].set_ylabel("Size (MiB, log scale)")
    axes[1].set_title(
        f"Serialized Footprint ({bundle_size_bytes / 1024.0:.1f} KiB vs {fp_mib[1]:.1f} MiB / {image_mb_si:.1f} MB SI)"
    )
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("SentinelX 2.0 Stage 4A — Runtime Memory & Container Footprint")
    plt.tight_layout()
    plt.savefig(reports_dir / "memory_and_footprint_comparison.png", dpi=150)
    plt.close(fig)


def run_stage4a_benchmarks(
    reports_dir: Path = STAGE4A_REPORTS,
    n_runs: int = NUM_RUNS,
) -> dict[str, Any]:
    reports_dir.mkdir(parents=True, exist_ok=True)
    fixture_path = reports_dir / "dev_replay_fixture.json"
    if not fixture_path.exists():
        raise FileNotFoundError(f"Development replay fixture missing: {fixture_path}")

    docker_env = collect_docker_environment(reports_dir)
    checksums = json.loads((STAGE4A_ARTIFACTS / "expected_checksums.json").read_text(encoding="utf-8"))
    bundle_size_bytes = int(checksums["total_bundle_bytes"])
    image_size_bytes = int(docker_env["edge_image"]["size_bytes"])

    # 1. Windows host baseline (3 independent runs, threads=1)
    raw_runs: list[dict[str, Any]] = []
    for run_idx in range(1, n_runs + 1):
        res = _run_windows_host_probe(fixture_path)
        res["run_index"] = run_idx
        res["label"] = "Windows Host Reference (.venv-v2)"
        raw_runs.append(res)

    # 2. Linux container configurations (3 independent runs each)
    for cfg in CONTAINER_CONFIGS:
        for run_idx in range(1, n_runs + 1):
            res = _run_container_config_once(cfg, fixture_path, run_idx)
            raw_runs.append(res)

    # 3. Verify Windows vs Linux numerical parity across all successful container configs
    win_ref = [r for r in raw_runs if r["config"] == "windows_host_reference" and r["succeeded"]][0]["probe"]["parity_payload"]
    win_first5 = np.asarray(win_ref["scaled_first5_rows"], dtype=np.float32)
    win_raw = np.asarray(win_ref["raw_predictions_cycles"], dtype=np.float32)
    win_clip = np.asarray(win_ref["predictions_rul_cycles"], dtype=np.float32)

    parity_checks = []
    for cfg in CONTAINER_CONFIGS:
        ok_runs = [r for r in raw_runs if r["config"] == cfg["name"] and r["succeeded"]]
        if not ok_runs:
            parity_checks.append(
                {"config": cfg["name"], "checked": False, "reason": "No successful runs"}
            )
            continue
        linux_p = ok_runs[0]["probe"]["parity_payload"]
        lin_first5 = np.asarray(linux_p["scaled_first5_rows"], dtype=np.float32)
        lin_raw = np.asarray(linux_p["raw_predictions_cycles"], dtype=np.float32)
        lin_clip = np.asarray(linux_p["predictions_rul_cycles"], dtype=np.float32)

        np.testing.assert_allclose(lin_first5, win_first5, rtol=PREPROC_PARITY_RTOL, atol=PREPROC_PARITY_ATOL)
        np.testing.assert_allclose(lin_raw, win_raw, rtol=PRED_PARITY_RTOL, atol=PRED_PARITY_ATOL)
        np.testing.assert_allclose(lin_clip, win_clip, rtol=PRED_PARITY_RTOL, atol=PRED_PARITY_ATOL)

        parity_checks.append(
            {
                "config": cfg["name"],
                "checked": True,
                "records_checked": len(win_clip),
                "scaled_bytes_sha256_match": linux_p["scaled_bytes_sha256"] == win_ref["scaled_bytes_sha256"],
                "scaled_first5_max_abs_diff": float(np.max(np.abs(lin_first5 - win_first5))),
                "raw_pred_max_abs_diff": float(np.max(np.abs(lin_raw - win_raw))),
                "raw_pred_mean_abs_diff": float(np.mean(np.abs(lin_raw - win_raw))),
                "clipped_pred_max_abs_diff": float(np.max(np.abs(lin_clip - win_clip))),
                "passed": True,
            }
        )

    parity_report = {
        "fixture_path": str(fixture_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "windows_scaled_bytes_sha256": win_ref["scaled_bytes_sha256"],
        "tolerances": {
            "preprocessing": {"atol": PREPROC_PARITY_ATOL, "rtol": PREPROC_PARITY_RTOL},
            "predictions": {"atol": PRED_PARITY_ATOL, "rtol": PRED_PARITY_RTOL},
        },
        "checks": parity_checks,
    }
    (reports_dir / "linux_parity_report.json").write_text(
        json.dumps(parity_report, indent=2),
        encoding="utf-8",
    )

    # 4. Aggregate summary table (preserving individual run data in JSON)
    ordered_configs = ["windows_host_reference"] + [c["name"] for c in CONTAINER_CONFIGS]
    summary_rows: list[dict[str, Any]] = []

    for cfg_name in ordered_configs:
        all_runs = [r for r in raw_runs if r["config"] == cfg_name]
        ok_runs = [r for r in all_runs if r["succeeded"]]
        oom_count = sum(1 for r in all_runs if r.get("oom_killed"))
        failed_count = len(all_runs) - len(ok_runs)

        cold_m, cold_s = _mean_std([r["cold_startup_ms"] for r in ok_runs])
        init_m, init_s = _mean_std([r["probe"]["init_ms"] for r in ok_runs])
        mo_p50_m, mo_p50_s = _mean_std([r["probe"]["model_only_single_ms"]["p50_ms"] for r in ok_runs])
        mo_p95_m, mo_p95_s = _mean_std([r["probe"]["model_only_single_ms"]["p95_ms"] for r in ok_runs])
        mo_p99_m, mo_p99_s = _mean_std([r["probe"]["model_only_single_ms"]["p99_ms"] for r in ok_runs])
        e2e_p50_m, e2e_p50_s = _mean_std([r["probe"]["end_to_end_single_ms"]["p50_ms"] for r in ok_runs])
        e2e_p95_m, e2e_p95_s = _mean_std([r["probe"]["end_to_end_single_ms"]["p95_ms"] for r in ok_runs])
        e2e_p99_m, e2e_p99_s = _mean_std([r["probe"]["end_to_end_single_ms"]["p99_ms"] for r in ok_runs])
        e2e_stps_m, e2e_stps_s = _mean_std([r["probe"]["end_to_end_single_throughput_sps"] for r in ok_runs])
        mo_btps_m, mo_btps_s = _mean_std([r["probe"]["model_only_batch128_throughput_sps"] for r in ok_runs])
        e2e_btps_m, e2e_btps_s = _mean_std([r["probe"]["end_to_end_batch128_throughput_sps"] for r in ok_runs])

        rss_m, rss_s = _mean_std([r["probe"]["proc_status"].get("steady", {}).get("vm_rss_mib") for r in ok_runs])
        hwm_m, hwm_s = _mean_std([r["probe"]["proc_status"].get("steady", {}).get("vm_hwm_mib") for r in ok_runs])
        cg_cur_m, cg_cur_s = _mean_std([r["probe"]["cgroup_v2"].get("memory_current_mib") for r in ok_runs])
        cg_pk_m, cg_pk_s = _mean_std([r["probe"]["cgroup_v2"].get("memory_peak_mib") for r in ok_runs])

        cg_sample = ok_runs[0]["probe"]["cgroup_v2"] if ok_runs else {}
        thr_sample = ok_runs[0]["probe"]["threads"] if ok_runs else {}
        cg_throttled = [
            r["probe"]["cgroup_v2"].get("cpu_stat", {}).get("nr_throttled")
            for r in ok_runs
            if r["probe"]["cgroup_v2"].get("supported")
        ]
        throt_m, _ = _mean_std([float(x) for x in cg_throttled if x is not None])

        summary_rows.append(
            {
                "config": cfg_name,
                "total_runs": len(all_runs),
                "succeeded_runs": len(ok_runs),
                "failed_runs": failed_count,
                "oom_killed_runs": oom_count,
                "cgroup_cpu_max": cg_sample.get("cpu_max_raw"),
                "cgroup_effective_cpus": cg_sample.get("effective_cpu_quota"),
                "cgroup_memory_max_mib": cg_sample.get("memory_max_mib"),
                "proc_threads": thr_sample.get("proc_threads"),
                "cold_startup_ms_mean": cold_m,
                "cold_startup_ms_std": cold_s,
                "init_ms_mean": init_m,
                "init_ms_std": init_s,
                "model_only_single_p50_ms_mean": mo_p50_m,
                "model_only_single_p50_ms_std": mo_p50_s,
                "model_only_single_p95_ms_mean": mo_p95_m,
                "model_only_single_p95_ms_std": mo_p95_s,
                "model_only_single_p99_ms_mean": mo_p99_m,
                "model_only_single_p99_ms_std": mo_p99_s,
                "end_to_end_single_p50_ms_mean": e2e_p50_m,
                "end_to_end_single_p50_ms_std": e2e_p50_s,
                "end_to_end_single_p95_ms_mean": e2e_p95_m,
                "end_to_end_single_p95_ms_std": e2e_p95_s,
                "end_to_end_single_p99_ms_mean": e2e_p99_m,
                "end_to_end_single_p99_ms_std": e2e_p99_s,
                "end_to_end_single_tps_mean": e2e_stps_m,
                "end_to_end_single_tps_std": e2e_stps_s,
                "model_only_batch128_tps_mean": mo_btps_m,
                "model_only_batch128_tps_std": mo_btps_s,
                "end_to_end_batch128_tps_mean": e2e_btps_m,
                "end_to_end_batch128_tps_std": e2e_btps_s,
                "proc_vm_rss_mib_mean": rss_m,
                "proc_vm_rss_mib_std": rss_s,
                "proc_vm_hwm_mib_mean": hwm_m,
                "proc_vm_hwm_mib_std": hwm_s,
                "cgroup_memory_current_mib_mean": cg_cur_m,
                "cgroup_memory_current_mib_std": cg_cur_s,
                "cgroup_memory_peak_mib_mean": cg_pk_m,
                "cgroup_memory_peak_mib_std": cg_pk_s,
                "cgroup_nr_throttled_mean": throt_m,
                "model_bundle_bytes": bundle_size_bytes,
                "docker_image_bytes": image_size_bytes if cfg_name != "windows_host_reference" else None,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(reports_dir / "container_benchmarks.csv", index=False)
    _generate_charts(summary_df, image_size_bytes, bundle_size_bytes, reports_dir)

    # Trim duplicate large parity arrays from raw_runs JSON after parity checks
    compact_runs = []
    for r in raw_runs:
        r_copy = dict(r)
        if r_copy.get("probe") is not None:
            p_copy = dict(r_copy["probe"])
            p_copy.pop("parity_payload", None)
            r_copy["probe"] = p_copy
        compact_runs.append(r_copy)

    full_json = {
        "methodology": {
            "host_os": platform.platform(),
            "host_processor": platform.processor(),
            "independent_runs": n_runs,
            "threads": {
                "intra_op_num_threads": 1,
                "inter_op_num_threads": 1,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
            },
            "single_warmup": 100,
            "single_reps": 1000,
            "batch128_warmup": 20,
            "batch128_reps": 200,
            "container_security_flags": ["--read-only", "--network=none", "non-root edgeuser"],
        },
        "docker_environment": docker_env,
        "summary": summary_rows,
        "individual_runs": compact_runs,
    }
    (reports_dir / "container_benchmarks.json").write_text(
        json.dumps(full_json, indent=2),
        encoding="utf-8",
    )
    return full_json


if __name__ == "__main__":
    res = run_stage4a_benchmarks()
    df = pd.DataFrame(res["summary"])
    cols = [
        "config",
        "succeeded_runs",
        "oom_killed_runs",
        "cold_startup_ms_mean",
        "model_only_single_p50_ms_mean",
        "end_to_end_single_p50_ms_mean",
        "end_to_end_single_p95_ms_mean",
        "end_to_end_batch128_tps_mean",
        "proc_vm_hwm_mib_mean",
        "cgroup_memory_peak_mib_mean",
    ]
    print("=== Stage 4A Container Benchmark Summary ===")
    print(df[cols].round(4).to_string(index=False))
