"""PyTorch and LightGBM model definitions, seeding, and checkpoint helpers."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn


def set_global_seeds(seed: int = 42, deterministic: bool = True) -> None:
    """Set Python, NumPy, and PyTorch CPU seeds for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True)


def count_trainable_parameters(model: nn.Module) -> int:
    """Return total trainable parameter count for a PyTorch model."""
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def postprocess_rul_predictions(
    predictions: np.ndarray,
    clip_negative: bool = True,
) -> np.ndarray:
    """Apply identical postprocessing across all models."""
    arr = np.asarray(predictions, dtype=np.float32).reshape(-1)
    if clip_negative:
        return np.clip(arr, 0.0, None)
    return arr


class MLPRegressor(nn.Module):
    """
    Lightweight tabular MLP using the latest engine observation.

    Tensor shapes:
        Input:  (B, F)
        Hidden1: (B, 64)
        Hidden2: (B, 32)
        Output: (B, 1)
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, int] = (64, 32),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {input_dim}")

        h1, h2 = hidden_dims
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout

        self.net = nn.Sequential(
            nn.Linear(input_dim, h1),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CausalCNN1D(nn.Module):
    """
    Lightweight strictly causal 1D-CNN for fixed-length sensor windows.

    Tensor shapes (with default channels=32, kernel_size=3, head_dim=16, T=30):
        Input:       (B, F, T)
        LeftPad1:    (B, F, T + 2)
        Conv1 + ReLU:(B, 32, T)
        LeftPad2:    (B, 32, T + 2)
        Conv2 + ReLU:(B, 32, T)
        Pool:        (B, 32, 1)  via AdaptiveAvgPool1d(1)
        Flatten:     (B, 32)
        HeadLinear1: (B, 16) + ReLU
        Output:      (B, 1)
    """

    def __init__(
        self,
        input_dim: int,
        channels: int = 32,
        kernel_size: int = 3,
        head_dim: int = 16,
    ) -> None:
        super().__init__()
        if input_dim < 1:
            raise ValueError(f"input_dim must be >= 1, got {input_dim}")
        if kernel_size < 1:
            raise ValueError(f"kernel_size must be >= 1, got {kernel_size}")

        self.input_dim = input_dim
        self.channels = channels
        self.kernel_size = kernel_size
        self.head_dim = head_dim
        left_pad = kernel_size - 1

        self.backbone = nn.Sequential(
            nn.ConstantPad1d((left_pad, 0), 0.0),
            nn.Conv1d(input_dim, channels, kernel_size=kernel_size, padding=0),
            nn.ReLU(),
            nn.ConstantPad1d((left_pad, 0), 0.0),
            nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=0),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(start_dim=1),
        )
        self.head = nn.Sequential(
            nn.Linear(channels, head_dim),
            nn.ReLU(),
            nn.Linear(head_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        return self.head(features)


def save_torch_artifact(
    model: nn.Module,
    model_dir: Path,
    model_type: str,
    model_kwargs: dict[str, Any],
    features: list[str],
    training_config: dict[str, Any],
    history: dict[str, Any],
) -> Path:
    """Save PyTorch weights, architecture config, feature order, and training history."""
    model_dir.mkdir(parents=True, exist_ok=True)
    weights_path = model_dir / "weights.pt"
    torch.save(
        {
            "model_type": model_type,
            "model_kwargs": model_kwargs,
            "state_dict": model.state_dict(),
        },
        weights_path,
    )
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "model_kwargs": model_kwargs,
                "trainable_parameters": count_trainable_parameters(model),
                "training_config": training_config,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (model_dir / "features.json").write_text(
        json.dumps({"features": features}, indent=2),
        encoding="utf-8",
    )
    (model_dir / "history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )
    return weights_path


def load_torch_artifact(model_dir: Path) -> tuple[nn.Module, dict[str, Any], list[str]]:
    """Load a saved PyTorch model, metadata, and expected feature order."""
    weights_path = model_dir / "weights.pt"
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=True)
    model_type = checkpoint["model_type"]
    model_kwargs = dict(checkpoint["model_kwargs"])

    if model_type == "MLPRegressor":
        if "hidden_dims" in model_kwargs:
            model_kwargs["hidden_dims"] = tuple(model_kwargs["hidden_dims"])
        model: nn.Module = MLPRegressor(**model_kwargs)
    elif model_type == "CausalCNN1D":
        model = CausalCNN1D(**model_kwargs)
    else:
        raise ValueError(f"Unknown saved model_type: {model_type}")

    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    features_payload = json.loads((model_dir / "features.json").read_text(encoding="utf-8"))
    return model, checkpoint["model_kwargs"], list(features_payload["features"])


@torch.no_grad()
def predict_torch(
    model: nn.Module,
    inputs: np.ndarray,
    batch_size: int = 512,
    clip_negative: bool = True,
) -> np.ndarray:
    """Run batched CPU inference for a PyTorch model with shared postprocessing."""
    model.eval()
    preds: list[np.ndarray] = []
    tensor_inputs = torch.from_numpy(np.ascontiguousarray(inputs, dtype=np.float32))
    for start in range(0, len(tensor_inputs), batch_size):
        batch = tensor_inputs[start : start + batch_size]
        out = model(batch).squeeze(-1).cpu().numpy()
        preds.append(np.atleast_1d(out))

    raw = np.concatenate(preds, axis=0) if preds else np.empty((0,), dtype=np.float32)
    return postprocess_rul_predictions(raw, clip_negative=clip_negative)
