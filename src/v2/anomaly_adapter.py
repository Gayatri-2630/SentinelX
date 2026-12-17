"""Anomaly scoring adapters and observed FD001 sensor-range validator."""

from __future__ import annotations

import atexit
import json
import math
import queue
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from src.v2.config import REPO_ROOT


DEFAULT_LEGACY_PYTHON = REPO_ROOT / ".venv" / "Scripts" / "python.exe"
DEFAULT_ANOMALY_MODEL = REPO_ROOT / "models" / "sentinelx_anomaly_detector.joblib"
DEFAULT_BRIDGE_SCRIPT = REPO_ROOT / "src" / "v2" / "anomaly_bridge_worker.py"
DEFAULT_RANGES_PATH = REPO_ROOT / "models" / "v2" / "stage3" / "sensor_ranges_fd001.json"


@dataclass(frozen=True)
class AnomalyScoreResult:
    """Structured outcome from an anomaly scorer (never silently normal on failure)."""

    available: bool
    score: float | None
    threshold: float | None
    is_anomaly: bool | None
    latency_ms: float
    source: str
    error_code: str | None = None
    error_message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AnomalyScorer(Protocol):
    """Protocol implemented by direct, bridged, or mock anomaly scorers."""

    def score_one(self, reading: Mapping[str, Any]) -> AnomalyScoreResult:
        ...

    def close(self) -> None:
        ...


class DirectAnomalyScorer:
    """Attempts direct joblib load in current Python env; degrades cleanly on mismatch."""

    def __init__(self, model_path: Path = DEFAULT_ANOMALY_MODEL) -> None:
        self.model_path = Path(model_path)
        self.available = False
        self.pipeline = None
        self.features: list[str] = []
        self.threshold: float | None = None
        self.load_error_code: str | None = None
        self.load_error_message: str | None = None

        try:
            import joblib

            bundle = joblib.load(self.model_path)
            self.pipeline = bundle["pipeline"]
            self.features = list(bundle["features"])
            self.threshold = float(bundle["threshold"])
            self.available = True
        except Exception as exc:
            self.load_error_code = "ANOMALY_MODEL_INCOMPATIBLE"
            self.load_error_message = f"{type(exc).__name__}: {exc}"

    def score_one(self, reading: Mapping[str, Any]) -> AnomalyScoreResult:
        t0 = time.perf_counter_ns()
        if not self.available or self.pipeline is None or self.threshold is None:
            return AnomalyScoreResult(
                available=False,
                score=None,
                threshold=None,
                is_anomaly=None,
                latency_ms=(time.perf_counter_ns() - t0) / 1e6,
                source="direct_joblib",
                error_code=self.load_error_code or "ANOMALY_MODEL_UNAVAILABLE",
                error_message=self.load_error_message,
            )

        try:
            import pandas as pd

            df = pd.DataFrame([{f: float(reading[f]) for f in self.features}], columns=self.features)
            if not np.isfinite(df.to_numpy(dtype=np.float64)).all():
                raise ValueError("Non-finite feature value in reading.")
            score = float(self.pipeline.decision_function(df)[0])
            return AnomalyScoreResult(
                available=True,
                score=score,
                threshold=self.threshold,
                is_anomaly=bool(score <= self.threshold),
                latency_ms=(time.perf_counter_ns() - t0) / 1e6,
                source="direct_joblib",
            )
        except Exception as exc:
            return AnomalyScoreResult(
                available=False,
                score=None,
                threshold=self.threshold,
                is_anomaly=None,
                latency_ms=(time.perf_counter_ns() - t0) / 1e6,
                source="direct_joblib",
                error_code="ANOMALY_INFERENCE_FAILED",
                error_message=f"{type(exc).__name__}: {exc}",
            )

    def close(self) -> None:
        return None


class PersistentBridgeAnomalyScorer:
    """
    Persistent JSON-lines subprocess bridge to legacy `.venv` for the frozen
    Isolation Forest model (`models/sentinelx_anomaly_detector.joblib`).
    """

    def __init__(
        self,
        python_executable: Path = DEFAULT_LEGACY_PYTHON,
        worker_script: Path = DEFAULT_BRIDGE_SCRIPT,
        model_path: Path = DEFAULT_ANOMALY_MODEL,
        startup_timeout_sec: float = 15.0,
        request_timeout_sec: float = 2.0,
    ) -> None:
        self.python_executable = Path(python_executable)
        self.worker_script = Path(worker_script)
        self.model_path = Path(model_path)
        self.startup_timeout_sec = float(startup_timeout_sec)
        self.request_timeout_sec = float(request_timeout_sec)

        self._proc: subprocess.Popen[str] | None = None
        self._line_queue: queue.Queue[str | None] = queue.Queue()
        self._reader_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._closed = False

        self.available = False
        self.threshold: float | None = None
        self.features: list[str] = []
        self.startup_error: str | None = None

        self._start_worker()
        atexit.register(self.close)

    @property
    def child_pid(self) -> int | None:
        return self._proc.pid if self._proc is not None and self._proc.poll() is None else None

    def _reader_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            for line in self._proc.stdout:
                self._line_queue.put(line)
        finally:
            self._line_queue.put(None)  # EOF sentinel

    def _start_worker(self) -> None:
        if not self.python_executable.exists():
            self.startup_error = f"Legacy Python executable not found: {self.python_executable}"
            return
        if not self.worker_script.exists():
            self.startup_error = f"Bridge worker script not found: {self.worker_script}"
            return
        if not self.model_path.exists():
            self.startup_error = f"Anomaly model not found: {self.model_path}"
            return

        try:
            self._proc = subprocess.Popen(
                [str(self.python_executable), "-u", str(self.worker_script), str(self.model_path)],
                cwd=str(REPO_ROOT),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._reader_thread.start()

            raw_handshake = self._line_queue.get(timeout=self.startup_timeout_sec)
            if raw_handshake is None:
                stderr_out = self._proc.stderr.read() if self._proc.stderr else ""
                self.startup_error = f"Bridge exited during startup: {stderr_out.strip()}"
                self.close()
                return

            handshake = json.loads(raw_handshake)
            if handshake.get("status") != "ready":
                self.startup_error = handshake.get("error", "Unknown bridge startup error")
                self.close()
                return

            self.threshold = float(handshake["threshold"])
            self.features = list(handshake["features"])
            self.available = True
        except Exception as exc:
            self.startup_error = f"{type(exc).__name__}: {exc}"
            self.close()

    def score_batch(self, readings: Sequence[Mapping[str, Any]]) -> list[AnomalyScoreResult]:
        t0 = time.perf_counter_ns()
        if not readings:
            return []

        with self._lock:
            if (
                self._closed
                or not self.available
                or self._proc is None
                or self._proc.poll() is not None
                or self._proc.stdin is None
            ):
                err_msg = self.startup_error or "Anomaly bridge subprocess is not running."
                elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
                return [
                    AnomalyScoreResult(
                        available=False,
                        score=None,
                        threshold=self.threshold,
                        is_anomaly=None,
                        latency_ms=elapsed_ms,
                        source="persistent_venv_bridge",
                        error_code="BRIDGE_UNAVAILABLE",
                        error_message=err_msg,
                    )
                    for _ in readings
                ]

            req_id = uuid.uuid4().hex
            clean_readings = [
                {k: float(v) for k, v in r.items() if k in self.features}
                for r in readings
            ]
            payload = {"request_id": req_id, "readings": clean_readings}
            try:
                self._proc.stdin.write(json.dumps(payload) + "\n")
                self._proc.stdin.flush()

                deadline = time.monotonic() + self.request_timeout_sec
                resp: dict[str, Any] | None = None
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"Bridge request {req_id} timed out after {self.request_timeout_sec:.2f}s"
                        )
                    line = self._line_queue.get(timeout=remaining)
                    if line is None:
                        raise RuntimeError("Bridge subprocess terminated unexpectedly (EOF).")
                    parsed = json.loads(line)
                    if parsed.get("request_id") == req_id:
                        resp = parsed
                        break

                if not resp.get("ok"):
                    raise RuntimeError(resp.get("error", "Bridge returned ok=false"))

                scores = resp["scores"]
                flags = resp["is_anomaly"]
                threshold = float(resp["threshold"])
                if len(scores) != len(readings) or len(flags) != len(readings):
                    raise ValueError("Bridge response length mismatch.")

                elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
                results: list[AnomalyScoreResult] = []
                for sc, fl in zip(scores, flags):
                    sc_val = float(sc)
                    if not math.isfinite(sc_val) or not isinstance(fl, bool):
                        raise ValueError("Bridge returned invalid score or flag.")
                    results.append(
                        AnomalyScoreResult(
                            available=True,
                            score=sc_val,
                            threshold=threshold,
                            is_anomaly=fl,
                            latency_ms=elapsed_ms,
                            source="persistent_venv_bridge",
                        )
                    )
                return results
            except (TimeoutError, queue.Empty) as exc:
                self.available = False
                self.startup_error = str(exc) or f"Bridge request {req_id} timed out"
                self._force_terminate()
                elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
                return [
                    AnomalyScoreResult(
                        available=False,
                        score=None,
                        threshold=self.threshold,
                        is_anomaly=None,
                        latency_ms=elapsed_ms,
                        source="persistent_venv_bridge",
                        error_code="BRIDGE_TIMEOUT",
                        error_message=self.startup_error,
                    )
                    for _ in readings
                ]
            except Exception as exc:
                if self._proc is None or self._proc.poll() is not None:
                    self.available = False
                    code = "BRIDGE_CRASHED"
                else:
                    code = "BRIDGE_PROTOCOL_OR_VALUE_ERROR"
                elapsed_ms = (time.perf_counter_ns() - t0) / 1e6
                return [
                    AnomalyScoreResult(
                        available=False,
                        score=None,
                        threshold=self.threshold,
                        is_anomaly=None,
                        latency_ms=elapsed_ms,
                        source="persistent_venv_bridge",
                        error_code=code,
                        error_message=f"{type(exc).__name__}: {exc}",
                    )
                    for _ in readings
                ]

    def score_one(self, reading: Mapping[str, Any]) -> AnomalyScoreResult:
        return self.score_batch([reading])[0]

    def _force_terminate(self) -> None:
        if self._proc is None:
            return
        try:
            # Terminate any Windows venv launcher grandchild workers first.
            try:
                import psutil

                parent = psutil.Process(self._proc.pid)
                for child in parent.children(recursive=True):
                    try:
                        child.terminate()
                    except Exception:
                        pass
            except Exception:
                pass

            if self._proc.poll() is None:
                self._proc.terminate()
                self._proc.wait(timeout=1.5)
        except Exception:
            try:
                self._proc.kill()
                self._proc.wait(timeout=1.0)
            except Exception:
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.available = False
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._proc.stdin.write(
                    json.dumps({"request_id": "shutdown", "command": "shutdown"}) + "\n"
                )
                self._proc.stdin.flush()
                self._proc.wait(timeout=2.0)
        except Exception:
            pass
        finally:
            self._force_terminate()
            for pipe in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                try:
                    if pipe is not None:
                        pipe.close()
                except Exception:
                    pass

    def __enter__(self) -> "PersistentBridgeAnomalyScorer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


@dataclass(frozen=True)
class RangeValidationResult:
    """Observed FD001 sensor-range inspection output."""

    within_observed_ranges: bool
    warning_count: int
    warnings: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SensorRangeValidator:
    """Pure-Python validator against frozen FD001 observed training ranges."""

    def __init__(self, ranges_path: Path = DEFAULT_RANGES_PATH) -> None:
        self.ranges_path = Path(ranges_path)
        self.training_ranges: dict[str, dict[str, float]] = json.loads(
            self.ranges_path.read_text(encoding="utf-8")
        )

    def inspect(self, reading: Mapping[str, Any]) -> RangeValidationResult:
        warnings: list[dict[str, Any]] = []
        for col, limits in self.training_ranges.items():
            if col not in reading:
                warnings.append(
                    {
                        "feature": col,
                        "value": None,
                        "training_min": limits["min"],
                        "training_max": limits["max"],
                        "message": "Missing feature for range validation",
                    }
                )
                continue
            val = float(reading[col])
            if not math.isfinite(val) or val < limits["min"] or val > limits["max"]:
                warnings.append(
                    {
                        "feature": col,
                        "value": val,
                        "training_min": limits["min"],
                        "training_max": limits["max"],
                        "message": "Outside observed FD001 training range",
                    }
                )
        return RangeValidationResult(
            within_observed_ranges=len(warnings) == 0,
            warning_count=len(warnings),
            warnings=warnings,
        )
