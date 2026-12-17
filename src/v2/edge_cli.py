"""Lightweight offline CLI for Stage 4A Linux edge ONNX RUL inference."""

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

from src.v2.edge_preprocessing import EdgeValidationError
from src.v2.edge_runtime import EdgeInferenceError, EdgeOnnxRulPredictor


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ONNX_PATH = REPO_ROOT / "models" / "v2" / "stage2" / "mlp_fp32.onnx"
DEFAULT_PREPROC_PATH = REPO_ROOT / "models" / "v2" / "stage3" / "edge_preprocessor.json"
DEFAULT_CHECKSUMS_PATH = REPO_ROOT / "models" / "v2" / "stage4a" / "expected_checksums.json"


class ChecksumMismatchError(RuntimeError):
    """Raised when a frozen edge artifact fails SHA-256 verification."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifact_checksums(
    checksums_path: Path = DEFAULT_CHECKSUMS_PATH,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Verify SHA-256 digests against independently recorded expected values."""
    expected = json.loads(Path(checksums_path).read_text(encoding="utf-8"))
    results: dict[str, Any] = {}
    for key, meta in expected["artifacts"].items():
        target = repo_root / meta["path"]
        if not target.exists():
            raise ChecksumMismatchError(f"Required edge artifact missing: {meta['path']}")
        actual_size = target.stat().st_size
        actual_sha = sha256_file(target)
        if actual_size != int(meta["size_bytes"]):
            raise ChecksumMismatchError(
                f"Size mismatch for {meta['path']}: expected {meta['size_bytes']}, got {actual_size}"
            )
        if actual_sha != meta["sha256"]:
            raise ChecksumMismatchError(
                f"SHA-256 mismatch for {meta['path']}: expected {meta['sha256']}, got {actual_sha}"
            )
        results[key] = {
            "path": meta["path"],
            "size_bytes": actual_size,
            "sha256": actual_sha,
            "verified": True,
        }
    return results


def _load_json_input(input_arg: str) -> Any:
    if input_arg == "-":
        raw = sys.stdin.read()
    else:
        raw = Path(input_arg).read_text(encoding="utf-8")
    return json.loads(raw)


def _thread_env_snapshot() -> dict[str, str | None]:
    return {
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
    }


def _build_predictor(threads: int, verify_checksums: bool) -> tuple[EdgeOnnxRulPredictor, dict[str, Any] | None]:
    checksum_report = verify_artifact_checksums() if verify_checksums else None
    predictor = EdgeOnnxRulPredictor(
        onnx_path=DEFAULT_ONNX_PATH,
        edge_preprocessor_path=DEFAULT_PREPROC_PATH,
        model_format="onnx_fp32_edge",
        intra_op_num_threads=threads,
        inter_op_num_threads=1,
        clip_negative_rul=True,
    )
    return predictor, checksum_report


def cmd_verify(threads: int) -> dict[str, Any]:
    t0 = time.perf_counter_ns()
    predictor, checksum_report = _build_predictor(threads=threads, verify_checksums=True)
    heavy_present = [
        mod
        for mod in ("pandas", "sklearn", "torch", "joblib", "lightgbm")
        if mod in sys.modules
    ]
    if heavy_present:
        raise RuntimeError(f"Unexpected heavy runtime modules loaded: {heavy_present}")

    uid = os.getuid() if hasattr(os, "getuid") else None
    return {
        "status": "verified",
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": platform.python_version(),
        "uid": uid,
        "is_non_root": (uid is not None and uid != 0) if uid is not None else None,
        "execution_provider": predictor.execution_provider,
        "intra_op_num_threads": predictor.intra_op_num_threads,
        "inter_op_num_threads": predictor.inter_op_num_threads,
        "thread_env": _thread_env_snapshot(),
        "heavy_modules_loaded": heavy_present,
        "checksums": checksum_report,
        "startup_verify_ms": (time.perf_counter_ns() - t0) / 1e6,
    }


def cmd_predict(input_arg: str, threads: int, skip_checksum: bool) -> dict[str, Any]:
    predictor, checksum_report = _build_predictor(
        threads=threads, verify_checksums=not skip_checksum
    )
    payload = _load_json_input(input_arg)
    if not isinstance(payload, dict):
        raise EdgeValidationError("Single prediction input must be a JSON object.")
    res = predictor.predict_one(payload)
    return {
        **res.to_dict(),
        "checksums_verified": checksum_report is not None,
        "thread_env": _thread_env_snapshot(),
    }


def cmd_replay(input_arg: str, threads: int, skip_checksum: bool) -> dict[str, Any]:
    predictor, checksum_report = _build_predictor(
        threads=threads, verify_checksums=not skip_checksum
    )
    if input_arg == "-":
        raw_text = sys.stdin.read()
    else:
        raw_text = Path(input_arg).read_text(encoding="utf-8")

    stripped = raw_text.strip()
    if not stripped:
        raise EdgeValidationError("Replay input is empty.")

    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict) and "records" in parsed:
            records = parsed["records"]
        elif isinstance(parsed, list):
            records = parsed
        else:
            raise EdgeValidationError("JSON replay input must be a list or {'records': [...]}.")
    except json.JSONDecodeError:
        records = [json.loads(line) for line in stripped.splitlines() if line.strip()]

    batch_res = predictor.predict_batch(records)
    return {
        "mode": "edge_rul_replay",
        "record_count": batch_res.batch_size,
        "predictions_rul_cycles": batch_res.predictions_rul_cycles,
        "raw_predictions_cycles": batch_res.raw_predictions_cycles,
        "batch_latency_ms": batch_res.latency_ms,
        "execution_provider": batch_res.execution_provider,
        "checksums_verified": checksum_report is not None,
    }


def cmd_diagnose_check(input_arg: str, threads: int) -> dict[str, Any]:
    """Demonstrate explicit UNKNOWN state when anomaly model is absent in edge container."""
    predictor, _ = _build_predictor(threads=threads, verify_checksums=True)
    payload = _load_json_input(input_arg)
    if not isinstance(payload, dict):
        raise EdgeValidationError("Diagnostic check input must be a JSON object.")
    rul_res = predictor.predict_one(payload)
    return {
        "deployment_scope": "lightweight_rul_edge_container",
        "state": "UNKNOWN",
        "rul_available": True,
        "predicted_rul_cycles": rul_res.predicted_rul_cycles,
        "anomaly_available": False,
        "reason_codes": ["ANOMALY_MODEL_UNAVAILABLE_IN_EDGE_CONTAINER"],
        "note": (
            "Lightweight edge container executes ONNX RUL inference only. "
            "Because the legacy scikit-learn Isolation Forest bridge is Windows-specific "
            "and excluded from this image, full diagnostic evaluation returns UNKNOWN "
            "rather than silently assuming NORMAL."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SentinelX Stage 4A Edge RUL CLI")
    parser.add_argument("--threads", type=int, default=1, help="ONNX intra-op CPU threads")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("verify", help="Verify artifact checksums, non-root user, and runtime deps")

    p_pred = sub.add_parser("predict", help="Predict RUL for a single JSON reading")
    p_pred.add_argument("--input", required=True, help="JSON file path or '-' for stdin")
    p_pred.add_argument("--skip-checksum", action="store_true")

    p_rep = sub.add_parser("replay", help="Batch RUL replay over JSON or JSONL telemetry")
    p_rep.add_argument("--input", required=True, help="JSON/JSONL file path or '-' for stdin")
    p_rep.add_argument("--skip-checksum", action="store_true")

    p_diag = sub.add_parser(
        "diagnose-check",
        help="Verify explicit UNKNOWN diagnostic fallback when anomaly detector is absent",
    )
    p_diag.add_argument("--input", required=True, help="JSON file path or '-' for stdin")

    args = parser.parse_args(argv)
    try:
        if args.command == "verify":
            out = cmd_verify(threads=args.threads)
        elif args.command == "predict":
            out = cmd_predict(args.input, threads=args.threads, skip_checksum=args.skip_checksum)
        elif args.command == "replay":
            out = cmd_replay(args.input, threads=args.threads, skip_checksum=args.skip_checksum)
        elif args.command == "diagnose-check":
            out = cmd_diagnose_check(args.input, threads=args.threads)
        else:
            raise ValueError(f"Unknown command: {args.command}")
        sys.stdout.write(json.dumps(out) + "\n")
        return 0
    except (ChecksumMismatchError, EdgeValidationError, EdgeInferenceError, json.JSONDecodeError, FileNotFoundError, ValueError) as exc:
        sys.stderr.write(json.dumps({"error_type": type(exc).__name__, "error": str(exc)}) + "\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
