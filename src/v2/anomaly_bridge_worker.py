"""Persistent JSON-lines subprocess worker running in legacy .venv for anomaly scoring.

Reads JSON-line requests from stdin and returns Isolation Forest scores using the
unchanged `models/sentinelx_anomaly_detector.joblib` artifact.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ANOMALY_MODEL_PATH = REPO_ROOT / "models" / "sentinelx_anomaly_detector.joblib"


def _emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def main() -> int:
    model_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_ANOMALY_MODEL_PATH
    try:
        bundle = joblib.load(model_path)
        pipeline = bundle["pipeline"]
        features = list(bundle["features"])
        threshold = float(bundle["threshold"])
    except Exception as exc:
        _emit({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        return 1

    _emit(
        {
            "status": "ready",
            "threshold": threshold,
            "feature_count": len(features),
            "features": features,
        }
    )

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("request_id")
            if req.get("command") == "shutdown":
                _emit({"request_id": req_id, "ok": True, "shutdown": True})
                return 0

            readings = req.get("readings")
            if not isinstance(readings, list) or not readings:
                raise ValueError("'readings' must be a non-empty list of dicts.")

            df = pd.DataFrame(readings)
            missing = [f for f in features if f not in df.columns]
            if missing:
                raise ValueError(f"Missing anomaly features: {missing}")
            df = df[features]
            if not np.isfinite(df.to_numpy(dtype=np.float64)).all():
                raise ValueError("Non-finite values in anomaly scoring request.")

            scores = pipeline.decision_function(df)
            scores_list = [float(s) for s in scores]
            flags_list = [bool(s <= threshold) for s in scores_list]
            _emit(
                {
                    "request_id": req_id,
                    "ok": True,
                    "scores": scores_list,
                    "is_anomaly": flags_list,
                    "threshold": threshold,
                }
            )
        except Exception as exc:
            _emit(
                {
                    "request_id": req_id,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
