"""Central configuration for SentinelX 2.0 Stage 1."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "6. Turbofan Engine Degradation Simulation Data Set"
ARTIFACTS_DIR = REPO_ROOT / "models" / "v2" / "stage1"
REPORTS_DIR = REPO_ROOT / "reports" / "v2" / "stage1"

DATASET_SUBSET = "FD001"
EXPECTED_COLUMNS = (
    ["unit", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)
CANDIDATE_FEATURES = (
    [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
    + ["cycle"]
)


@dataclass(frozen=True)
class Stage1Config:
    """Reproducible configuration for Stage 1 training and evaluation."""

    dataset: str = DATASET_SUBSET
    random_seed: int = 42
    val_size: float = 0.2
    std_threshold: float = 1e-9
    window_size: int = 30
    padding_strategy: str = "left_edge_replicate"
    clip_negative_rul: bool = True

    # CPU-friendly execution bounds
    cpu_threads: int = 4

    # PyTorch training configuration
    batch_size: int = 128
    max_epochs: int = 60
    early_stopping_patience: int = 8
    min_delta: float = 1e-4
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    mlp_hidden_dims: tuple[int, int] = (64, 32)
    mlp_dropout: float = 0.1
    cnn_channels: int = 32
    cnn_kernel_size: int = 3
    cnn_head_dim: int = 16

    # Lifecycle fractional observation points
    observation_fractions: tuple[float, ...] = (0.25, 0.50, 0.75, 0.90, 1.00)

    def lightgbm_params(self) -> dict[str, Any]:
        """Return LightGBM hyperparameters aligned with the v1 baseline."""
        return {
            "n_estimators": 500,
            "learning_rate": 0.03,
            "num_leaves": 15,
            "max_depth": 5,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "random_state": self.random_seed,
            "verbosity": -1,
            "n_jobs": self.cpu_threads,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a JSON-compatible dictionary."""
        return asdict(self)
