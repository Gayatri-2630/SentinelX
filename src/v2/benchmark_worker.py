"""Isolated per-runtime subprocess benchmark worker.

Each runtime imports ONLY the libraries required for its own execution:
- onnx_*: onnxruntime, numpy, psutil (plus joblib/pandas/sklearn only in end_to_end mode)
- pytorch_fp32: torch, numpy, psutil (plus joblib/pandas/sklearn only in end_to_end mode)
- lightgbm: lightgbm, joblib, numpy, psutil (plus pandas/sklearn only in end_to_end mode)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import psutil


MEMORY_SAMPLE_INTERVAL_SEC = 0.002  # 2 ms sampling interval


class RssPeakMonitor:
    """Poll process RSS at a fixed interval to capture sampled peak memory."""

    def __init__(self, interval_sec: float = MEMORY_SAMPLE_INTERVAL_SEC) -> None:
        self.process = psutil.Process(os.getpid())
        self.interval_sec = interval_sec
        self.peak_bytes = self.process.memory_info().rss
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def current_rss_bytes(self) -> int:
        return int(self.process.memory_info().rss)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            rss = self.process.memory_info().rss
            if rss > self.peak_bytes:
                self.peak_bytes = rss
            time.sleep(self.interval_sec)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> int:
        self._stop_event.set()
        self._thread.join(timeout=1.0)
        final_rss = self.current_rss_bytes()
        if final_rss > self.peak_bytes:
            self.peak_bytes = final_rss
        return int(self.peak_bytes)


def _summarize_ns(samples_ns: list[int]) -> dict[str, float]:
    arr_ms = np.asarray(samples_ns, dtype=np.float64) / 1e6
    return {
        "min_ms": float(np.min(arr_ms)),
        "p50_ms": float(np.percentile(arr_ms, 50)),
        "p95_ms": float(np.percentile(arr_ms, 95)),
        "p99_ms": float(np.percentile(arr_ms, 99)),
        "mean_ms": float(np.mean(arr_ms)),
    }


def _clip_rul(arr: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(arr, dtype=np.float32).reshape(-1), 0.0, None)


def _compute_mae_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    diff = y_true.astype(np.float64) - y_pred.astype(np.float64)
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    return mae, rmse


def _build_runner(
    runtime_name: str,
    mode: str,
    threads: int,
    stage1_dir: Path,
    stage2_dir: Path,
    x_scaled: np.ndarray,
    x_unscaled: np.ndarray,
    raw_df: Any,
    raw_dicts: list[dict[str, float]],
) -> tuple[Callable[[], Any], Callable[[], np.ndarray], Callable[[], np.ndarray], Callable[[], np.ndarray], dict[str, Any]]:
    """Import ONLY runtime-specific packages and return load/infer callables."""
    preproc_path = stage1_dir / "preprocessing.joblib"

    if runtime_name.startswith("onnx_"):
        import onnxruntime as ort

        assert "torch" not in sys.modules, "ONNX worker must not import torch!"
        assert "lightgbm" not in sys.modules, "ONNX worker must not import lightgbm!"

        onnx_map = {
            "onnx_fp32": stage2_dir / "mlp_fp32.onnx",
            "onnx_int8_dynamic": stage2_dir / "mlp_int8_dynamic.onnx",
            "onnx_int8_static_qdq": stage2_dir / "mlp_int8_static_qdq.onnx",
        }
        model_path = onnx_map[runtime_name]

        if mode == "end_to_end":
            from src.v2.runtime import OnnxRulPredictor

            assert "torch" not in sys.modules
            assert "lightgbm" not in sys.modules

            def loader() -> OnnxRulPredictor:
                return OnnxRulPredictor(
                    onnx_path=model_path,
                    preprocessing_path=preproc_path,
                    model_format=runtime_name,
                    intra_op_num_threads=threads,
                    inter_op_num_threads=1,
                    clip_negative_rul=True,
                )

            def infer_single(predictor: OnnxRulPredictor) -> np.ndarray:
                res = predictor.predict_one(raw_dicts[0])
                return np.array([res.predicted_rul_cycles], dtype=np.float32)

            def infer_batch128(predictor: OnnxRulPredictor) -> np.ndarray:
                res = predictor.predict_batch(raw_df.iloc[:128])
                return np.asarray(res.predictions_rul_cycles, dtype=np.float32)

            def infer_full(predictor: OnnxRulPredictor) -> np.ndarray:
                res = predictor.predict_batch(raw_df)
                return np.asarray(res.predictions_rul_cycles, dtype=np.float32)

            runtime_meta = {
                "execution_provider": "CPUExecutionProvider",
                "intra_op_num_threads": threads,
                "inter_op_num_threads": 1,
                "model_file": str(model_path),
                "requires_preprocessing": True,
            }
        else:
            x1 = np.ascontiguousarray(x_scaled[:1], dtype=np.float32)
            x128 = np.ascontiguousarray(x_scaled[:128], dtype=np.float32)
            xfull = np.ascontiguousarray(x_scaled, dtype=np.float32)

            def loader() -> tuple[ort.InferenceSession, str, str]:
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = threads
                opts.inter_op_num_threads = 1
                sess = ort.InferenceSession(
                    str(model_path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                return sess, sess.get_inputs()[0].name, sess.get_outputs()[0].name

            def infer_single(handle: tuple[ort.InferenceSession, str, str]) -> np.ndarray:
                sess, in_name, out_name = handle
                return _clip_rul(sess.run([out_name], {in_name: x1})[0])

            def infer_batch128(handle: tuple[ort.InferenceSession, str, str]) -> np.ndarray:
                sess, in_name, out_name = handle
                return _clip_rul(sess.run([out_name], {in_name: x128})[0])

            def infer_full(handle: tuple[ort.InferenceSession, str, str]) -> np.ndarray:
                sess, in_name, out_name = handle
                return _clip_rul(sess.run([out_name], {in_name: xfull})[0])

            runtime_meta = {
                "execution_provider": "CPUExecutionProvider",
                "intra_op_num_threads": threads,
                "inter_op_num_threads": 1,
                "model_file": str(model_path),
                "requires_preprocessing": False,
            }

        return loader, infer_single, infer_batch128, infer_full, runtime_meta

    if runtime_name == "pytorch_fp32":
        import torch
        from src.v2.models import load_torch_artifact

        assert "onnxruntime" not in sys.modules, "PyTorch worker must not import onnxruntime!"
        assert "lightgbm" not in sys.modules, "PyTorch worker must not import lightgbm!"

        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        mlp_dir = stage1_dir / "mlp"

        if mode == "end_to_end":
            import pandas as pd
            from src.v2.features import Stage1Preprocessor

            def loader() -> tuple[Any, Stage1Preprocessor]:
                model, _, _ = load_torch_artifact(mlp_dir)
                preproc = Stage1Preprocessor.load(preproc_path)
                return model, preproc

            def infer_single(handle: tuple[Any, Stage1Preprocessor]) -> np.ndarray:
                model, preproc = handle
                df_one = pd.DataFrame([raw_dicts[0]])
                arr = preproc.transform_tabular(df_one)
                with torch.no_grad():
                    out = model(torch.from_numpy(arr)).numpy()
                return _clip_rul(out)

            def infer_batch128(handle: tuple[Any, Stage1Preprocessor]) -> np.ndarray:
                model, preproc = handle
                arr = preproc.transform_tabular(raw_df.iloc[:128])
                with torch.no_grad():
                    out = model(torch.from_numpy(arr)).numpy()
                return _clip_rul(out)

            def infer_full(handle: tuple[Any, Stage1Preprocessor]) -> np.ndarray:
                model, preproc = handle
                arr = preproc.transform_tabular(raw_df)
                with torch.no_grad():
                    out = model(torch.from_numpy(arr)).numpy()
                return _clip_rul(out)

            runtime_meta = {
                "execution_provider": "PyTorch CPU",
                "intra_op_num_threads": threads,
                "inter_op_num_threads": 1,
                "model_file": str(mlp_dir / "weights.pt"),
                "requires_preprocessing": True,
            }
        else:
            t1 = torch.from_numpy(np.array(x_scaled[:1], dtype=np.float32, copy=True))
            t128 = torch.from_numpy(np.array(x_scaled[:128], dtype=np.float32, copy=True))
            tfull = torch.from_numpy(np.array(x_scaled, dtype=np.float32, copy=True))

            def loader() -> Any:
                model, _, _ = load_torch_artifact(mlp_dir)
                return model

            def infer_single(model: Any) -> np.ndarray:
                with torch.no_grad():
                    out = model(t1).numpy()
                return _clip_rul(out)

            def infer_batch128(model: Any) -> np.ndarray:
                with torch.no_grad():
                    out = model(t128).numpy()
                return _clip_rul(out)

            def infer_full(model: Any) -> np.ndarray:
                with torch.no_grad():
                    out = model(tfull).numpy()
                return _clip_rul(out)

            runtime_meta = {
                "execution_provider": "PyTorch CPU",
                "intra_op_num_threads": threads,
                "inter_op_num_threads": 1,
                "model_file": str(mlp_dir / "weights.pt"),
                "requires_preprocessing": False,
            }

        return loader, infer_single, infer_batch128, infer_full, runtime_meta

    if runtime_name == "lightgbm":
        import joblib
        import lightgbm  # noqa: F401

        assert "torch" not in sys.modules, "LightGBM worker must not import torch!"
        assert "onnxruntime" not in sys.modules, "LightGBM worker must not import onnxruntime!"

        lgb_path = stage1_dir / "lightgbm" / "model.joblib"

        if mode == "end_to_end":
            import pandas as pd
            from src.v2.features import Stage1Preprocessor

            def loader() -> tuple[Any, Stage1Preprocessor]:
                bundle = joblib.load(lgb_path)
                model = bundle["model"]
                model.set_params(n_jobs=threads)
                preproc = Stage1Preprocessor.load(preproc_path)
                return model, preproc

            def infer_single(handle: tuple[Any, Stage1Preprocessor]) -> np.ndarray:
                model, preproc = handle
                df_one = pd.DataFrame([raw_dicts[0]])
                arr = preproc.transform_unscaled(df_one)
                return _clip_rul(model.predict(arr))

            def infer_batch128(handle: tuple[Any, Stage1Preprocessor]) -> np.ndarray:
                model, preproc = handle
                arr = preproc.transform_unscaled(raw_df.iloc[:128])
                return _clip_rul(model.predict(arr))

            def infer_full(handle: tuple[Any, Stage1Preprocessor]) -> np.ndarray:
                model, preproc = handle
                arr = preproc.transform_unscaled(raw_df)
                return _clip_rul(model.predict(arr))

            runtime_meta = {
                "execution_provider": "LightGBM CPU",
                "intra_op_num_threads": threads,
                "inter_op_num_threads": 1,
                "model_file": str(lgb_path),
                "requires_preprocessing": True,
            }
        else:
            x1 = np.ascontiguousarray(x_unscaled[:1], dtype=np.float32)
            x128 = np.ascontiguousarray(x_unscaled[:128], dtype=np.float32)
            xfull = np.ascontiguousarray(x_unscaled, dtype=np.float32)

            def loader() -> Any:
                bundle = joblib.load(lgb_path)
                model = bundle["model"]
                model.set_params(n_jobs=threads)
                return model

            def infer_single(model: Any) -> np.ndarray:
                return _clip_rul(model.predict(x1))

            def infer_batch128(model: Any) -> np.ndarray:
                return _clip_rul(model.predict(x128))

            def infer_full(model: Any) -> np.ndarray:
                return _clip_rul(model.predict(xfull))

            runtime_meta = {
                "execution_provider": "LightGBM CPU",
                "intra_op_num_threads": threads,
                "inter_op_num_threads": 1,
                "model_file": str(lgb_path),
                "requires_preprocessing": False,
            }

        return loader, infer_single, infer_batch128, infer_full, runtime_meta

    raise ValueError(f"Unsupported runtime: {runtime_name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--runtime",
        required=True,
        choices=[
            "lightgbm",
            "pytorch_fp32",
            "onnx_fp32",
            "onnx_int8_dynamic",
            "onnx_int8_static_qdq",
        ],
    )
    parser.add_argument("--mode", required=True, choices=["model_only", "end_to_end"])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--stage1-dir", required=True, type=Path)
    parser.add_argument("--stage2-dir", required=True, type=Path)
    parser.add_argument("--single-warmup", type=int, default=100)
    parser.add_argument("--single-reps", type=int, default=1000)
    parser.add_argument("--batch-warmup", type=int, default=20)
    parser.add_argument("--batch-reps", type=int, default=200)
    parser.add_argument("--full-warmup", type=int, default=5)
    parser.add_argument("--full-reps", type=int, default=30)
    parser.add_argument("--init-reps", type=int, default=10)
    args = parser.parse_args()

    x_scaled = np.load(args.cache_dir / "x_val_scaled.npy")
    x_unscaled = np.load(args.cache_dir / "x_val_unscaled.npy")
    y_val = np.load(args.cache_dir / "y_val.npy")

    raw_df = None
    raw_dicts: list[dict[str, float]] = []
    if args.mode == "end_to_end":
        import pandas as pd

        raw_df = pd.read_pickle(args.cache_dir / "val_df.pkl")
        raw_dicts = [raw_df.iloc[0].to_dict()]

    loader, infer_single, infer_batch128, infer_full, runtime_meta = _build_runner(
        runtime_name=args.runtime,
        mode=args.mode,
        threads=args.threads,
        stage1_dir=args.stage1_dir,
        stage2_dir=args.stage2_dir,
        x_scaled=x_scaled,
        x_unscaled=x_unscaled,
        raw_df=raw_df,
        raw_dicts=raw_dicts,
    )

    monitor = RssPeakMonitor(interval_sec=MEMORY_SAMPLE_INTERVAL_SEC)
    baseline_rss_bytes = monitor.current_rss_bytes()
    monitor.start()

    # First load timed + measured for post-load RSS without extra session copies.
    t0 = time.perf_counter_ns()
    handle = loader()
    first_init_ns = time.perf_counter_ns() - t0
    post_load_rss_bytes = monitor.current_rss_bytes()

    # Additional init timing checks (keeping peak monitor running; drop extra refs immediately).
    init_times_ns = [first_init_ns]
    for _ in range(max(0, args.init_reps - 1)):
        ti0 = time.perf_counter_ns()
        tmp_handle = loader()
        init_times_ns.append(time.perf_counter_ns() - ti0)
        del tmp_handle

    # 1. Single-reading latency (batch=1)
    for _ in range(args.single_warmup):
        _ = infer_single(handle)
    single_ns: list[int] = []
    for _ in range(args.single_reps):
        ts = time.perf_counter_ns()
        _ = infer_single(handle)
        single_ns.append(time.perf_counter_ns() - ts)

    # 2. Mini-batch throughput (batch=128)
    for _ in range(args.batch_warmup):
        _ = infer_batch128(handle)
    batch128_ns: list[int] = []
    for _ in range(args.batch_reps):
        tb = time.perf_counter_ns()
        _ = infer_batch128(handle)
        batch128_ns.append(time.perf_counter_ns() - tb)

    # 3. Full validation throughput & accuracy check (batch=4070)
    for _ in range(args.full_warmup):
        _ = infer_full(handle)
    full_ns: list[int] = []
    full_preds = np.empty((0,), dtype=np.float32)
    for _ in range(args.full_reps):
        tf = time.perf_counter_ns()
        full_preds = infer_full(handle)
        full_ns.append(time.perf_counter_ns() - tf)

    steady_rss_bytes = monitor.current_rss_bytes()
    sampled_peak_rss_bytes = monitor.stop()

    mae, rmse = _compute_mae_rmse(y_val, full_preds)

    single_stats = _summarize_ns(single_ns)
    batch128_stats = _summarize_ns(batch128_ns)
    full_stats = _summarize_ns(full_ns)
    init_stats = _summarize_ns(init_times_ns)

    bytes_per_mb = 1024.0 * 1024.0
    baseline_mb = baseline_rss_bytes / bytes_per_mb
    post_load_mb = post_load_rss_bytes / bytes_per_mb
    steady_mb = steady_rss_bytes / bytes_per_mb
    peak_mb = sampled_peak_rss_bytes / bytes_per_mb

    result = {
        "runtime": args.runtime,
        "mode": args.mode,
        "meta": runtime_meta,
        "imports_verified": {
            "torch_imported": "torch" in sys.modules,
            "onnxruntime_imported": "onnxruntime" in sys.modules,
            "lightgbm_imported": "lightgbm" in sys.modules,
        },
        "validation_rows": int(len(y_val)),
        "mae_cycles": mae,
        "rmse_cycles": rmse,
        "init_ms": init_stats,
        "single_latency_ms": single_stats,
        "batch128_latency_ms": batch128_stats,
        "batch128_throughput_sps": float(128.0 / (batch128_stats["mean_ms"] / 1000.0)),
        "full_val_latency_ms": full_stats,
        "full_val_throughput_sps": float(len(y_val) / (full_stats["mean_ms"] / 1000.0)),
        "memory_mb": {
            "sampling_interval_ms": MEMORY_SAMPLE_INTERVAL_SEC * 1000.0,
            "baseline_rss_mb": baseline_mb,
            "post_load_rss_mb": post_load_mb,
            "total_process_rss_mb": steady_mb,
            "incremental_load_rss_mb": post_load_mb - baseline_mb,
            "incremental_rss_mb": steady_mb - baseline_mb,
            "sampled_peak_rss_mb": peak_mb,
            "incremental_peak_rss_mb": peak_mb - baseline_mb,
        },
    }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
