"""Offline battery inference; training libraries are not imported."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .features import FEATURES, matrix, extract

class BatteryPredictor:
    def __init__(self, directory):
        import onnxruntime as ort
        directory = Path(directory)
        meta = json.loads((directory/"battery_preprocessor.json").read_text())
        if meta["features"] != list(FEATURES):
            raise ValueError("Feature order mismatch")
        self.mean = np.asarray(meta["mean"], dtype=np.float64)
        self.scale = np.asarray(meta["scale"], dtype=np.float64)
        if self.mean.shape != (len(FEATURES),) or self.scale.shape != self.mean.shape or not np.isfinite(self.mean).all() or not np.isfinite(self.scale).all() or (self.scale <= 0).any():
            raise ValueError("Invalid scaling metadata")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(directory/"battery_mlp_fp32.onnx"), opts,
                                            providers=["CPUExecutionProvider"])
    def predict_features(self, rows):
        scaled = ((matrix(rows)-self.mean)/self.scale).astype(np.float32)
        out = self.session.run(None, {self.session.get_inputs()[0].name:scaled})[0].reshape(-1)
        if len(out) != len(rows) or not np.isfinite(out).all():
            raise ValueError("Invalid model output")
        return out
    def predict(self, cycle, time_seconds, voltage, current):
        return float(self.predict_features([extract(cycle,time_seconds,voltage,current)])[0])
