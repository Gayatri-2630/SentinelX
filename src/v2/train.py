"""Stage 1 reproducible training pipeline for LightGBM, MLP, and 1D-CNN."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.v2.config import ARTIFACTS_DIR, Stage1Config
from src.v2.data import (
    load_fd001_training,
    save_split_manifest,
    split_train_validation_engines,
)
from src.v2.features import Stage1Preprocessor, build_causal_windows
from src.v2.models import (
    CausalCNN1D,
    MLPRegressor,
    count_trainable_parameters,
    postprocess_rul_predictions,
    save_torch_artifact,
    set_global_seeds,
)


def _train_torch_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: Stage1Config,
) -> dict[str, Any]:
    """Train a PyTorch regressor with deterministic seeding and early stopping."""
    generator = torch.Generator()
    generator.manual_seed(cfg.random_seed)

    train_dataset = TensorDataset(
        torch.from_numpy(np.array(X_train, dtype=np.float32, copy=True)),
        torch.from_numpy(np.array(y_train, dtype=np.float32, copy=True)).unsqueeze(-1),
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=generator,
    )

    X_val_tensor = torch.from_numpy(np.array(X_val, dtype=np.float32, copy=True))
    y_val_tensor = torch.from_numpy(
        np.array(y_val, dtype=np.float32, copy=True)
    ).unsqueeze(-1)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    criterion = nn.MSELoss()

    train_mse_history: list[float] = []
    val_mse_history: list[float] = []
    best_val_mse = float("inf")
    best_epoch = 0
    best_state_dict = copy.deepcopy(model.state_dict())
    epochs_without_improvement = 0
    stopped_epoch = 0

    start_time = time.perf_counter()

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        running_sq_error = 0.0
        total_samples = 0

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()

            batch_len = len(batch_x)
            running_sq_error += float(loss.item()) * batch_len
            total_samples += batch_len

        epoch_train_mse = running_sq_error / max(1, total_samples)

        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_tensor)
            epoch_val_mse = float(criterion(val_preds, y_val_tensor).item())

        train_mse_history.append(epoch_train_mse)
        val_mse_history.append(epoch_val_mse)
        stopped_epoch = epoch

        if epoch_val_mse < best_val_mse - cfg.min_delta:
            best_val_mse = epoch_val_mse
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cfg.early_stopping_patience:
                break

    # Always restore the best validation checkpoint rather than keeping the final epoch.
    model.load_state_dict(best_state_dict)
    model.eval()
    duration_sec = time.perf_counter() - start_time

    return {
        "best_epoch": best_epoch,
        "stopped_epoch": stopped_epoch,
        "early_stopped": stopped_epoch < cfg.max_epochs,
        "best_val_mse": best_val_mse,
        "best_val_rmse": float(np.sqrt(best_val_mse)),
        "training_duration_sec": round(duration_sec, 4),
        "train_mse_history": train_mse_history,
        "val_mse_history": val_mse_history,
    }


def run_stage1_training(
    cfg: Stage1Config = Stage1Config(),
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Execute Stage 1 data prep, preprocessing, and training for all 3 models."""
    torch.set_num_threads(cfg.cpu_threads)
    set_global_seeds(cfg.random_seed)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load FD001 training data and split at engine level (test_FD001 untouched).
    df = load_fd001_training()
    train_df, val_df, manifest = split_train_validation_engines(
        df,
        val_size=cfg.val_size,
        random_state=cfg.random_seed,
    )
    save_split_manifest(manifest, artifacts_dir / "split_manifest.json")

    # 2. Fit preprocessing strictly on training engines.
    preprocessor = Stage1Preprocessor(
        std_threshold=cfg.std_threshold,
        window_size=cfg.window_size,
        padding_strategy=cfg.padding_strategy,
    )
    preprocessor.fit(train_df)

    preproc_path = artifacts_dir / "preprocessing.joblib"
    preprocessor.save(preproc_path)

    active_features = preprocessor.active_features_
    input_dim = len(active_features)

    preproc_meta = {
        "active_features": active_features,
        "active_feature_count": input_dim,
        "dropped_features": preprocessor.dropped_features_,
        "std_threshold": cfg.std_threshold,
        "window_size": cfg.window_size,
        "padding_strategy": cfg.padding_strategy,
        "scaler_mean": preprocessor.scaler.mean_.tolist(),
        "scaler_scale": preprocessor.scaler.scale_.tolist(),
        "artifact_size_bytes": preproc_path.stat().st_size,
    }
    (artifacts_dir / "preprocessing_metadata.json").write_text(
        json.dumps(preproc_meta, indent=2),
        encoding="utf-8",
    )

    # Prepare consistent training and validation arrays.
    X_train_unscaled = preprocessor.transform_unscaled(train_df)
    X_val_unscaled = preprocessor.transform_unscaled(val_df)

    X_train_scaled = preprocessor.transform_tabular(train_df)
    X_val_scaled = preprocessor.transform_tabular(val_df)

    X_train_seq = build_causal_windows(
        train_df,
        X_train_scaled,
        window_size=cfg.window_size,
    )
    X_val_seq = build_causal_windows(
        val_df,
        X_val_scaled,
        window_size=cfg.window_size,
    )

    y_train = train_df["RUL"].to_numpy(dtype=np.float32)
    y_val = val_df["RUL"].to_numpy(dtype=np.float32)

    # 3. Train Model A: LightGBM baseline on designated training engines.
    set_global_seeds(cfg.random_seed)
    lgb_params = cfg.lightgbm_params()
    lgb_model = LGBMRegressor(**lgb_params)

    lgb_start = time.perf_counter()
    lgb_model.fit(X_train_unscaled, y_train)
    lgb_duration = time.perf_counter() - lgb_start

    lgb_val_preds = postprocess_rul_predictions(
        lgb_model.predict(X_val_unscaled),
        clip_negative=cfg.clip_negative_rul,
    )
    lgb_val_rmse = float(np.sqrt(mean_squared_error(y_val, lgb_val_preds)))
    lgb_val_mae = float(mean_absolute_error(y_val, lgb_val_preds))

    lgb_dir = artifacts_dir / "lightgbm"
    lgb_dir.mkdir(parents=True, exist_ok=True)
    lgb_path = lgb_dir / "model.joblib"
    joblib.dump(
        {
            "model": lgb_model,
            "features": active_features,
            "clip_negative_rul": cfg.clip_negative_rul,
        },
        lgb_path,
    )
    (lgb_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "LGBMRegressor",
                "hyperparameters": lgb_params,
                "stage1_config": cfg.to_dict(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (lgb_dir / "features.json").write_text(
        json.dumps({"features": active_features}, indent=2),
        encoding="utf-8",
    )
    lgb_history = {
        "training_duration_sec": round(lgb_duration, 4),
        "val_rmse": lgb_val_rmse,
        "val_mae": lgb_val_mae,
        "n_estimators_fitted": int(lgb_model.n_estimators),
    }
    (lgb_dir / "history.json").write_text(
        json.dumps(lgb_history, indent=2),
        encoding="utf-8",
    )

    # 4. Train Model B: Lightweight PyTorch MLP on latest standardized observation.
    set_global_seeds(cfg.random_seed)
    mlp_kwargs = {
        "input_dim": input_dim,
        "hidden_dims": cfg.mlp_hidden_dims,
        "dropout": cfg.mlp_dropout,
    }
    mlp_model = MLPRegressor(**mlp_kwargs)
    mlp_history = _train_torch_model(
        mlp_model,
        X_train_scaled,
        y_train,
        X_val_scaled,
        y_val,
        cfg,
    )
    mlp_dir = artifacts_dir / "mlp"
    save_torch_artifact(
        model=mlp_model,
        model_dir=mlp_dir,
        model_type="MLPRegressor",
        model_kwargs=mlp_kwargs,
        features=active_features,
        training_config=cfg.to_dict(),
        history=mlp_history,
    )

    # 5. Train Model C: Lightweight PyTorch Causal 1D-CNN on 30-cycle windows.
    set_global_seeds(cfg.random_seed)
    cnn_kwargs = {
        "input_dim": input_dim,
        "channels": cfg.cnn_channels,
        "kernel_size": cfg.cnn_kernel_size,
        "head_dim": cfg.cnn_head_dim,
    }
    cnn_model = CausalCNN1D(**cnn_kwargs)
    cnn_history = _train_torch_model(
        cnn_model,
        X_train_seq,
        y_train,
        X_val_seq,
        y_val,
        cfg,
    )
    cnn_dir = artifacts_dir / "cnn1d"
    save_torch_artifact(
        model=cnn_model,
        model_dir=cnn_dir,
        model_type="CausalCNN1D",
        model_kwargs=cnn_kwargs,
        features=active_features,
        training_config=cfg.to_dict(),
        history=cnn_history,
    )

    return {
        "manifest": manifest,
        "active_features": active_features,
        "dropped_features": preprocessor.dropped_features_,
        "lightgbm": {
            "duration_sec": lgb_history["training_duration_sec"],
            "artifact_bytes": lgb_path.stat().st_size,
        },
        "mlp": {
            "params": count_trainable_parameters(mlp_model),
            "best_epoch": mlp_history["best_epoch"],
            "stopped_epoch": mlp_history["stopped_epoch"],
            "duration_sec": mlp_history["training_duration_sec"],
            "artifact_bytes": (mlp_dir / "weights.pt").stat().st_size,
        },
        "cnn1d": {
            "params": count_trainable_parameters(cnn_model),
            "best_epoch": cnn_history["best_epoch"],
            "stopped_epoch": cnn_history["stopped_epoch"],
            "duration_sec": cnn_history["training_duration_sec"],
            "artifact_bytes": (cnn_dir / "weights.pt").stat().st_size,
        },
        "preprocessing_bytes": preproc_path.stat().st_size,
    }


if __name__ == "__main__":
    summary = run_stage1_training()
    print("=== Stage 1 Training Complete ===")
    print(json.dumps(summary, indent=2))
