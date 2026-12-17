"""FD001 data loading, validation, and engine-level split management."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.v2.config import DATA_DIR, EXPECTED_COLUMNS


def validate_cmapss_dataframe(df: pd.DataFrame) -> None:
    """Validate C-MAPSS schema, finite values, and monotonic per-engine cycles."""
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    values = df[EXPECTED_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite values (NaN or Inf) detected in dataset.")

    if (df["unit"] < 1).any():
        raise ValueError("Engine unit IDs must be >= 1.")

    if (df["cycle"] < 1).any():
        raise ValueError("Cycle numbers must be >= 1.")

    if not np.all(np.equal(np.mod(df["unit"].to_numpy(), 1), 0)):
        raise ValueError("Engine unit IDs must be integer-valued.")

    if not np.all(np.equal(np.mod(df["cycle"].to_numpy(), 1), 0)):
        raise ValueError("Cycle numbers must be integer-valued.")

    sorted_df = df.sort_values(["unit", "cycle"])
    cycle_diffs = sorted_df.groupby("unit", sort=False)["cycle"].diff().dropna()
    if (cycle_diffs <= 0).any():
        raise ValueError("Duplicate or non-increasing cycles detected within an engine.")


def load_fd001_training(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load and validate train_FD001.txt with raw uncapped linear RUL labels."""
    train_path = data_dir / "train_FD001.txt"
    if not train_path.exists():
        raise FileNotFoundError(f"FD001 training file not found: {train_path}")

    df = pd.read_csv(
        train_path,
        sep=r"\s+",
        header=None,
        names=EXPECTED_COLUMNS,
    )
    validate_cmapss_dataframe(df)

    df = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    df["unit"] = df["unit"].astype(np.int64)
    df["cycle"] = df["cycle"].astype(np.int64)

    max_cycles = df.groupby("unit", sort=False)["cycle"].transform("max")
    df["RUL"] = (max_cycles - df["cycle"]).astype(np.float32)
    return df


def split_train_validation_engines(
    df: pd.DataFrame,
    val_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split complete engines into disjoint training and validation partitions."""
    validate_cmapss_dataframe(df)
    if not 0.0 < val_size < 1.0:
        raise ValueError(f"val_size must be between 0 and 1, got {val_size}")

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=val_size,
        random_state=random_state,
    )
    train_idx, val_idx = next(splitter.split(df, groups=df["unit"]))

    train_df = (
        df.iloc[train_idx]
        .sort_values(["unit", "cycle"])
        .reset_index(drop=True)
    )
    val_df = (
        df.iloc[val_idx]
        .sort_values(["unit", "cycle"])
        .reset_index(drop=True)
    )

    train_units = sorted(int(u) for u in train_df["unit"].unique())
    val_units = sorted(int(u) for u in val_df["unit"].unique())
    overlap = set(train_units) & set(val_units)
    if overlap:
        raise AssertionError(f"Engine ID overlap detected between splits: {sorted(overlap)}")

    manifest: dict[str, Any] = {
        "dataset": "FD001",
        "split_method": "GroupShuffleSplit",
        "val_size": val_size,
        "random_state": random_state,
        "train_engine_count": len(train_units),
        "val_engine_count": len(val_units),
        "train_row_count": int(len(train_df)),
        "val_row_count": int(len(val_df)),
        "train_units": train_units,
        "val_units": val_units,
        "official_test_accessed": False,
    }
    return train_df, val_df, manifest


def save_split_manifest(manifest: dict[str, Any], path: Path) -> None:
    """Persist the engine split manifest as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def load_split_manifest(path: Path) -> dict[str, Any]:
    """Load a previously saved engine split manifest."""
    return json.loads(path.read_text(encoding="utf-8"))
