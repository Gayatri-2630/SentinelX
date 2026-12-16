"""Train-only preprocessing, constant-feature filtering, and causal windowing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.v2.config import CANDIDATE_FEATURES


@dataclass
class ConstantFeatureFilter:
    """Drop features whose training-set standard deviation is <= std_threshold."""

    std_threshold: float = 1e-9
    candidate_features: tuple[str, ...] = tuple(CANDIDATE_FEATURES)
    active_features_: list[str] = field(default_factory=list)
    dropped_features_: list[str] = field(default_factory=list)
    feature_stds_: dict[str, float] = field(default_factory=dict)

    def fit(self, df: pd.DataFrame) -> "ConstantFeatureFilter":
        """Identify non-constant features strictly from training observations."""
        missing = [col for col in self.candidate_features if col not in df.columns]
        if missing:
            raise ValueError(f"Missing candidate feature columns: {missing}")
        if df.empty:
            raise ValueError("Cannot fit ConstantFeatureFilter on empty DataFrame.")

        matrix = df[list(self.candidate_features)].to_numpy(dtype=np.float64)
        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite values detected while fitting ConstantFeatureFilter.")

        stds = np.std(matrix, axis=0, ddof=0)
        self.feature_stds_ = {
            col: float(val) for col, val in zip(self.candidate_features, stds)
        }
        self.active_features_ = [
            col
            for col in self.candidate_features
            if self.feature_stds_[col] > self.std_threshold
        ]
        self.dropped_features_ = [
            col
            for col in self.candidate_features
            if col not in self.active_features_
        ]

        if not self.active_features_:
            raise ValueError("No active features remain after constant-feature filtering.")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Select active features in exact fitted order."""
        if not self.active_features_:
            raise RuntimeError("ConstantFeatureFilter must be fitted before transform().")
        missing = [col for col in self.active_features_ if col not in df.columns]
        if missing:
            raise ValueError(f"Missing active feature columns: {missing}")

        subset = df[self.active_features_]
        if not np.isfinite(subset.to_numpy(dtype=np.float64)).all():
            raise ValueError("Non-finite values detected in input features.")
        return subset.copy()


class Stage1Preprocessor:
    """Train-only feature filtering, standardization, and window configuration."""

    def __init__(
        self,
        std_threshold: float = 1e-9,
        window_size: int = 30,
        padding_strategy: str = "left_edge_replicate",
        candidate_features: Sequence[str] = CANDIDATE_FEATURES,
    ) -> None:
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        if padding_strategy != "left_edge_replicate":
            raise ValueError(f"Unsupported padding_strategy: {padding_strategy}")

        self.std_threshold = std_threshold
        self.window_size = window_size
        self.padding_strategy = padding_strategy
        self.candidate_features = tuple(candidate_features)
        self.feature_filter = ConstantFeatureFilter(
            std_threshold=std_threshold,
            candidate_features=self.candidate_features,
        )
        self.scaler = StandardScaler()
        self.active_features_: list[str] = []
        self.dropped_features_: list[str] = []

    def fit(self, train_df: pd.DataFrame) -> "Stage1Preprocessor":
        """Fit constant-feature filter and StandardScaler on training rows only."""
        self.feature_filter.fit(train_df)
        self.active_features_ = list(self.feature_filter.active_features_)
        self.dropped_features_ = list(self.feature_filter.dropped_features_)

        filtered_train = self.feature_filter.transform(train_df)
        self.scaler.fit(filtered_train.to_numpy(dtype=np.float64))
        return self

    def transform_tabular(self, df: pd.DataFrame) -> np.ndarray:
        """Return standardized float32 tabular matrix (N, F) in active feature order."""
        if not self.active_features_:
            raise RuntimeError("Stage1Preprocessor must be fitted before transform().")
        filtered = self.feature_filter.transform(df)
        scaled = self.scaler.transform(filtered.to_numpy(dtype=np.float64))
        return scaled.astype(np.float32)

    def transform_unscaled(self, df: pd.DataFrame) -> np.ndarray:
        """Return unscaled float32 matrix (N, F) in active feature order."""
        if not self.active_features_:
            raise RuntimeError("Stage1Preprocessor must be fitted before transform().")
        filtered = self.feature_filter.transform(df)
        return filtered.to_numpy(dtype=np.float32)

    def save(self, path: Path) -> None:
        """Persist fitted preprocessor artifact via joblib."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path) -> "Stage1Preprocessor":
        """Load a fitted preprocessor artifact from disk."""
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected {cls.__name__}, got {type(obj).__name__}")
        return obj


def build_causal_windows(
    df: pd.DataFrame,
    feature_matrix: np.ndarray,
    window_size: int = 30,
) -> np.ndarray:
    """
    Construct strictly causal per-engine windows of shape (N, F, window_size).

    For an engine trajectory ordered by cycle, the window for index i contains
    observations [max(0, i - window_size + 1) .. i]. When fewer than window_size
    observations exist (i + 1 < window_size), the earliest observation (index 0 of
    that engine) is replicated on the left so all windows have length window_size
    without crossing engine boundaries or accessing future cycles (> i).
    """
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    if len(df) != len(feature_matrix):
        raise ValueError(
            f"Row count mismatch: df has {len(df)} rows, matrix has {len(feature_matrix)}."
        )
    if df.empty:
        raise ValueError("Cannot build windows from an empty DataFrame.")
    if not np.isfinite(feature_matrix).all():
        raise ValueError("Non-finite values detected in feature_matrix.")

    units = df["unit"].to_numpy()
    cycles = df["cycle"].to_numpy()

    # Require rows to be grouped contiguously by engine and strictly increasing in cycle
    # so returned windows align 1-to-1 with input row order.
    seen_units: set[int] = set()
    prev_unit = None
    prev_cycle = None
    for u, c in zip(units, cycles):
        u_int = int(u)
        c_int = int(c)
        if u_int != prev_unit:
            if u_int in seen_units:
                raise ValueError(
                    "DataFrame must be grouped contiguously by unit and sorted by cycle."
                )
            seen_units.add(u_int)
            prev_unit = u_int
            prev_cycle = c_int
        else:
            if prev_cycle is not None and c_int <= prev_cycle:
                raise ValueError(
                    f"Cycles must be strictly increasing within unit {u_int}."
                )
            prev_cycle = c_int

    n_rows, n_features = feature_matrix.shape
    windows = np.empty((n_rows, n_features, window_size), dtype=np.float32)

    # Identify contiguous engine slices in exact row order.
    split_indices = np.flatnonzero(units[1:] != units[:-1]) + 1
    boundaries = np.concatenate(([0], split_indices, [n_rows]))

    for start, end in zip(boundaries[:-1], boundaries[1:]):
        engine_seq = feature_matrix[start:end]  # (M, F)
        m_steps = end - start
        earliest = engine_seq[0]  # (F,)

        for local_idx in range(m_steps):
            hist_start = max(0, local_idx - window_size + 1)
            hist = engine_seq[hist_start : local_idx + 1]  # (L, F)
            pad_len = window_size - len(hist)
            if pad_len > 0:
                pad_block = np.repeat(earliest[np.newaxis, :], pad_len, axis=0)
                seq = np.vstack((pad_block, hist))  # (window_size, F)
            else:
                seq = hist  # (window_size, F)

            # Transpose to channels-first (F, window_size) for PyTorch Conv1d
            windows[start + local_idx] = seq.T

    return windows
