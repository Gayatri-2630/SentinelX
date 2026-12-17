"""Isolated subprocess worker for Stage 3 edge vs. hybrid pipeline benchmarking."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil


MEMORY_SAMPLE_INTERVAL_SEC = 0.002


class MultiPidRssMonitor:
    """Poll parent + optional child PID RSS at 2 ms intervals."""

    def __init__(self, interval_sec: float = MEMORY_SAMPLE_INTERVAL_SEC) -> None:
        self.parent_proc = psutil.Process(os.getpid())
        self.child_pid: int | None = None
        self.child_proc: psutil.Process | None = None
        self.interval_sec = interval_sec
        self.peak_parent_bytes = self.parent_proc.memory_info().rss
        self.peak_child_bytes = 0
        self.peak_combined_bytes = self.peak_parent_bytes
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def set_child_pid(self, pid: int | None) -> None:
        self.child_pid = pid
        if pid is not None:
            try:
                self.child_proc = psutil.Process(pid)
            except psutil.NoSuchProcess:
                self.child_proc = None

    def current_rss_bytes(self) -> tuple[int, int, int]:
        p_rss = int(self.parent_proc.memory_info().rss)
        c_rss = 0
        if self.child_proc is not None:
            try:
                # Include recursive children (Windows venvlauncher.exe spawns real python.exe).
                c_rss = int(self.child_proc.memory_info().rss)
                for grandchild in self.child_proc.children(recursive=True):
                    try:
                        c_rss += int(grandchild.memory_info().rss)
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                c_rss = 0
        return p_rss, c_rss, p_rss + c_rss

    def _run(self) -> None:
        while not self._stop.is_set():
            p_rss, c_rss, comb = self.current_rss_bytes()
            if p_rss > self.peak_parent_bytes:
                self.peak_parent_bytes = p_rss
            if c_rss > self.peak_child_bytes:
                self.peak_child_bytes = c_rss
            if comb > self.peak_combined_bytes:
                self.peak_combined_bytes = comb
            time.sleep(self.interval_sec)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> tuple[int, int, int]:
        self._stop.set()
        self._thread.join(timeout=1.0)
        p_rss, c_rss, comb = self.current_rss_bytes()
        self.peak_parent_bytes = max(self.peak_parent_bytes, p_rss)
        self.peak_child_bytes = max(self.peak_child_bytes, c_rss)
        self.peak_combined_bytes = max(self.peak_combined_bytes, comb)
        return self.peak_parent_bytes, self.peak_child_bytes, self.peak_combined_bytes


def _summarize_ns(samples_ns: list[int]) -> dict[str, float]:
    arr = np.asarray(samples_ns, dtype=np.float64) / 1e6
    return {
        "min_ms": float(np.min(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "mean_ms": float(np.mean(arr)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pipeline",
        required=True,
        choices=["stage2_onnx_fp32", "stage3_edge_onnx_fp32", "stage3_hybrid_diagnostic"],
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--stage1-dir", required=True, type=Path)
    parser.add_argument("--stage2-dir", required=True, type=Path)
    parser.add_argument("--stage3-dir", required=True, type=Path)
    parser.add_argument("--single-warmup", type=int, default=100)
    parser.add_argument("--single-reps", type=int, default=1000)
    parser.add_argument("--batch-warmup", type=int, default=20)
    parser.add_argument("--batch-reps", type=int, default=200)
    args = parser.parse_args()

    records: list[dict[str, float]] = json.loads(
        (args.cache_dir / "val_records.json").read_text(encoding="utf-8")
    )
    onnx_path = args.stage2_dir / "mlp_fp32.onnx"

    if args.pipeline == "stage3_edge_onnx_fp32":
        from src.v2.edge_runtime import EdgeOnnxRulPredictor

        assert "pandas" not in sys.modules, "Edge runtime must not import pandas!"
        assert "sklearn" not in sys.modules, "Edge runtime must not import sklearn!"
        assert "torch" not in sys.modules, "Edge runtime must not import torch!"
        assert "joblib" not in sys.modules, "Edge runtime must not import joblib!"

        monitor = MultiPidRssMonitor()
        base_p, _, _ = monitor.current_rss_bytes()
        monitor.start()

        t_init0 = time.perf_counter_ns()
        rt = EdgeOnnxRulPredictor(
            onnx_path=onnx_path,
            edge_preprocessor_path=args.stage3_dir / "edge_preprocessor.json",
            intra_op_num_threads=args.threads,
            inter_op_num_threads=1,
        )
        init_ms = (time.perf_counter_ns() - t_init0) / 1e6
        post_p, post_c, post_comb = monitor.current_rss_bytes()

        for _ in range(args.single_warmup):
            _ = rt.predict_one(records[0])
        single_ns: list[int] = []
        for idx in range(args.single_reps):
            rec = records[idx % len(records)]
            ts = time.perf_counter_ns()
            _ = rt.predict_one(rec)
            single_ns.append(time.perf_counter_ns() - ts)

        batch128 = records[:128]
        for _ in range(args.batch_warmup):
            _ = rt.predict_batch(batch128)
        batch_ns: list[int] = []
        for _ in range(args.batch_reps):
            tb = time.perf_counter_ns()
            _ = rt.predict_batch(batch128)
            batch_ns.append(time.perf_counter_ns() - tb)

        steady_p, steady_c, steady_comb = monitor.current_rss_bytes()
        peak_p, peak_c, peak_comb = monitor.stop()
        imports_info = {
            "pandas_imported": "pandas" in sys.modules,
            "sklearn_imported": "sklearn" in sys.modules,
            "torch_imported": "torch" in sys.modules,
            "joblib_imported": "joblib" in sys.modules,
            "onnxruntime_imported": "onnxruntime" in sys.modules,
        }

    elif args.pipeline == "stage2_onnx_fp32":
        import pandas as pd
        from src.v2.runtime import OnnxRulPredictor

        val_df = pd.DataFrame(records)
        monitor = MultiPidRssMonitor()
        base_p, _, _ = monitor.current_rss_bytes()
        monitor.start()

        t_init0 = time.perf_counter_ns()
        rt = OnnxRulPredictor(
            onnx_path=onnx_path,
            preprocessing_path=args.stage1_dir / "preprocessing.joblib",
            intra_op_num_threads=args.threads,
            inter_op_num_threads=1,
        )
        init_ms = (time.perf_counter_ns() - t_init0) / 1e6
        post_p, post_c, post_comb = monitor.current_rss_bytes()

        for _ in range(args.single_warmup):
            _ = rt.predict_one(records[0])
        single_ns = []
        for idx in range(args.single_reps):
            rec = records[idx % len(records)]
            ts = time.perf_counter_ns()
            _ = rt.predict_one(rec)
            single_ns.append(time.perf_counter_ns() - ts)

        batch_df = val_df.iloc[:128]
        for _ in range(args.batch_warmup):
            _ = rt.predict_batch(batch_df)
        batch_ns = []
        for _ in range(args.batch_reps):
            tb = time.perf_counter_ns()
            _ = rt.predict_batch(batch_df)
            batch_ns.append(time.perf_counter_ns() - tb)

        steady_p, steady_c, steady_comb = monitor.current_rss_bytes()
        peak_p, peak_c, peak_comb = monitor.stop()
        imports_info = {
            "pandas_imported": "pandas" in sys.modules,
            "sklearn_imported": "sklearn" in sys.modules,
            "torch_imported": "torch" in sys.modules,
            "joblib_imported": "joblib" in sys.modules,
            "onnxruntime_imported": "onnxruntime" in sys.modules,
        }

    else:  # stage3_hybrid_diagnostic
        from src.v2.anomaly_adapter import PersistentBridgeAnomalyScorer, SensorRangeValidator
        from src.v2.diagnostics import DiagnosticConfig, DiagnosticEngine
        from src.v2.edge_runtime import EdgeOnnxRulPredictor
        from src.v2.telemetry import SENSOR_KEYS, SETTING_KEYS, TelemetryEvent

        now_val = 1_700_000_000.0
        monitor = MultiPidRssMonitor()
        base_p, _, _ = monitor.current_rss_bytes()
        monitor.start()

        t_init0 = time.perf_counter_ns()
        rt = EdgeOnnxRulPredictor(
            onnx_path=onnx_path,
            edge_preprocessor_path=args.stage3_dir / "edge_preprocessor.json",
            intra_op_num_threads=args.threads,
            inter_op_num_threads=1,
        )
        scorer = PersistentBridgeAnomalyScorer()
        if not scorer.available:
            raise RuntimeError(f"Anomaly bridge unavailable: {scorer.startup_error}")
        monitor.set_child_pid(scorer.child_pid)
        validator = SensorRangeValidator(args.stage3_dir / "sensor_ranges_fd001.json")
        cfg = DiagnosticConfig.from_json(args.stage3_dir / "diagnostic_config.json")
        engine = DiagnosticEngine(
            rul_predictor=rt,
            anomaly_scorer=scorer,
            range_validator=validator,
            config=cfg,
            clock_fn=lambda: now_val,
        )
        init_ms = (time.perf_counter_ns() - t_init0) / 1e6
        post_p, post_c, post_comb = monitor.current_rss_bytes()

        def _make_ev(idx: int, cyc: int) -> TelemetryEvent:
            rec = records[idx % len(records)]
            return TelemetryEvent(
                fleet_id="bench_fleet",
                asset_id="bench_engine_001",
                dataset_id="FD001_BENCH",
                cycle=cyc,
                timestamp=now_val,
                settings={k: float(rec[k]) for k in SETTING_KEYS},
                sensors={k: float(rec[k]) for k in SENSOR_KEYS},
                timestamp_source="synthetic_replay_clock",
            )

        cyc_counter = 1
        for i in range(args.single_warmup):
            _ = engine.process_event(_make_ev(i, cyc_counter))
            cyc_counter += 1

        single_ns = []
        for i in range(args.single_reps):
            ev = _make_ev(i, cyc_counter)
            cyc_counter += 1
            ts = time.perf_counter_ns()
            out = engine.process_event(ev)
            single_ns.append(time.perf_counter_ns() - ts)
            if not out.anomaly_available:
                raise RuntimeError(f"Hybrid benchmark anomaly error: {out.degraded_flags}")

        # Sequential pipeline processes events 1-by-1; measure 128-event stream window.
        batch_ns = []
        for _ in range(min(args.batch_reps, 10)):
            tb = time.perf_counter_ns()
            for j in range(128):
                _ = engine.process_event(_make_ev(j, cyc_counter))
                cyc_counter += 1
            batch_ns.append(time.perf_counter_ns() - tb)

        steady_p, steady_c, steady_comb = monitor.current_rss_bytes()
        peak_p, peak_c, peak_comb = monitor.stop()
        scorer.close()

        imports_info = {
            "pandas_imported": "pandas" in sys.modules,
            "sklearn_imported_in_parent": "sklearn" in sys.modules,
            "torch_imported": "torch" in sys.modules,
            "joblib_imported_in_parent": "joblib" in sys.modules,
            "onnxruntime_imported": "onnxruntime" in sys.modules,
            "anomaly_child_pid": monitor.child_pid,
        }

    single_stats = _summarize_ns(single_ns)
    batch_stats = _summarize_ns(batch_ns)
    mb = 1024.0 * 1024.0

    payload = {
        "pipeline": args.pipeline,
        "threads": args.threads,
        "imports_verified": imports_info,
        "init_ms": init_ms,
        "single_latency_ms": single_stats,
        "single_throughput_sps": float(1000.0 / single_stats["mean_ms"]),
        "batch128_latency_ms": batch_stats,
        "batch128_throughput_sps": float(128.0 / (batch_stats["mean_ms"] / 1000.0)),
        "memory_mb": {
            "sampling_interval_ms": MEMORY_SAMPLE_INTERVAL_SEC * 1000.0,
            "baseline_parent_rss_mb": base_p / mb,
            "post_init_parent_rss_mb": post_p / mb,
            "post_init_child_rss_mb": post_c / mb,
            "post_init_combined_rss_mb": post_comb / mb,
            "steady_parent_rss_mb": steady_p / mb,
            "steady_child_rss_mb": steady_c / mb,
            "steady_combined_rss_mb": steady_comb / mb,
            "incremental_parent_rss_mb": (steady_p - base_p) / mb,
            "sampled_peak_parent_rss_mb": peak_p / mb,
            "sampled_peak_child_rss_mb": peak_c / mb,
            "sampled_peak_combined_rss_mb": peak_comb / mb,
        },
    }
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
