"""Fair Stage 1 validation evaluation, lifecycle slices, and loss curves."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.v2.config import ARTIFACTS_DIR, REPORTS_DIR, Stage1Config  # noqa: E402
from src.v2.data import load_fd001_training, load_split_manifest  # noqa: E402
from src.v2.features import Stage1Preprocessor, build_causal_windows  # noqa: E402
from src.v2.models import (  # noqa: E402
    count_trainable_parameters,
    load_torch_artifact,
    postprocess_rul_predictions,
    predict_torch,
)


def _compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    mae = float(mean_absolute_error(actual, predicted))
    return {"MAE": round(mae, 4), "RMSE": round(rmse, 4)}


def _plot_loss_curve(
    history: dict[str, Any],
    title: str,
    output_path: Path,
) -> None:
    train_losses = history["train_mse_history"]
    val_losses = history["val_mse_history"]
    best_epoch = int(history["best_epoch"])
    epochs = list(range(1, len(train_losses) + 1))

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Training MSE", linewidth=2)
    plt.plot(epochs, val_losses, label="Validation MSE", linewidth=2)
    plt.axvline(
        best_epoch,
        color="gray",
        linestyle="--",
        linewidth=1.2,
        label=f"Best Checkpoint (Epoch {best_epoch})",
    )
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss (cycles^2)")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def run_stage1_evaluation(
    cfg: Stage1Config = Stage1Config(),
    artifacts_dir: Path = ARTIFACTS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> dict[str, Any]:
    """Evaluate LightGBM, MLP, and 1D-CNN on identical validation rows."""
    torch.set_num_threads(cfg.cpu_threads)
    reports_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_split_manifest(artifacts_dir / "split_manifest.json")
    preproc_path = artifacts_dir / "preprocessing.joblib"
    preprocessor = Stage1Preprocessor.load(preproc_path)

    train_units = set(manifest["train_units"])
    val_units = set(manifest["val_units"])
    assert train_units.isdisjoint(val_units), "Split manifest has overlapping engines!"

    df = load_fd001_training()
    val_df = (
        df[df["unit"].isin(val_units)]
        .sort_values(["unit", "cycle"])
        .reset_index(drop=True)
    )
    assert set(val_df["unit"].unique()) == val_units
    assert len(val_df) == manifest["val_row_count"]

    # Prepare identical validation inputs in exact saved feature order.
    X_val_unscaled = preprocessor.transform_unscaled(val_df)
    X_val_scaled = preprocessor.transform_tabular(val_df)
    X_val_seq = build_causal_windows(
        val_df,
        X_val_scaled,
        window_size=preprocessor.window_size,
    )
    y_val = val_df["RUL"].to_numpy(dtype=np.float32)

    # Load Model A: LightGBM
    lgb_path = artifacts_dir / "lightgbm" / "model.joblib"
    lgb_bundle = joblib.load(lgb_path)
    assert lgb_bundle["features"] == preprocessor.active_features_
    lgb_history = json.loads(
        (artifacts_dir / "lightgbm" / "history.json").read_text(encoding="utf-8")
    )
    lgb_raw = lgb_bundle["model"].predict(X_val_unscaled)
    lgb_preds = postprocess_rul_predictions(
        lgb_raw,
        clip_negative=cfg.clip_negative_rul,
    )

    # Load Model B: PyTorch MLP
    mlp_weights_path = artifacts_dir / "mlp" / "weights.pt"
    mlp_model, _, mlp_features = load_torch_artifact(artifacts_dir / "mlp")
    assert mlp_features == preprocessor.active_features_
    mlp_history = json.loads(
        (artifacts_dir / "mlp" / "history.json").read_text(encoding="utf-8")
    )
    mlp_preds = predict_torch(
        mlp_model,
        X_val_scaled,
        clip_negative=cfg.clip_negative_rul,
    )

    # Load Model C: PyTorch Causal 1D-CNN
    cnn_weights_path = artifacts_dir / "cnn1d" / "weights.pt"
    cnn_model, _, cnn_features = load_torch_artifact(artifacts_dir / "cnn1d")
    assert cnn_features == preprocessor.active_features_
    cnn_history = json.loads(
        (artifacts_dir / "cnn1d" / "history.json").read_text(encoding="utf-8")
    )
    cnn_preds = predict_torch(
        cnn_model,
        X_val_seq,
        clip_negative=cfg.clip_negative_rul,
    )

    assert len(lgb_preds) == len(mlp_preds) == len(cnn_preds) == len(val_df)

    preproc_bytes = preproc_path.stat().st_size

    model_specs = [
        (
            "LightGBM",
            lgb_preds,
            lgb_history["training_duration_sec"],
            None,
            lgb_path.stat().st_size,
            f"n_estimators={lgb_history['n_estimators_fitted']}",
        ),
        (
            "PyTorch MLP",
            mlp_preds,
            mlp_history["training_duration_sec"],
            count_trainable_parameters(mlp_model),
            mlp_weights_path.stat().st_size,
            f"best_epoch={mlp_history['best_epoch']}/{mlp_history['stopped_epoch']}",
        ),
        (
            "PyTorch 1D-CNN",
            cnn_preds,
            cnn_history["training_duration_sec"],
            count_trainable_parameters(cnn_model),
            cnn_weights_path.stat().st_size,
            f"best_epoch={cnn_history['best_epoch']}/{cnn_history['stopped_epoch']}",
        ),
    ]

    overall_rows = []
    for name, preds, duration, params, model_bytes, notes in model_specs:
        metrics = _compute_metrics(y_val, preds)
        overall_rows.append(
            {
                "model": name,
                "validation_rows": len(y_val),
                "MAE_cycles": metrics["MAE"],
                "RMSE_cycles": metrics["RMSE"],
                "training_duration_sec": duration,
                "trainable_parameters": params if params is not None else "N/A (tree ensemble)",
                "model_artifact_bytes": model_bytes,
                "preprocessing_artifact_bytes": preproc_bytes,
                "total_bundle_bytes": model_bytes + preproc_bytes,
                "notes": notes,
            }
        )

    overall_df = pd.DataFrame(overall_rows)
    overall_df.to_csv(reports_dir / "validation_comparison.csv", index=False)

    # 2. Fixed fractional observation points across each validation engine's lifetime.
    eval_frame = val_df[["unit", "cycle", "RUL"]].copy()
    eval_frame["max_cycle"] = eval_frame.groupby("unit", sort=False)["cycle"].transform("max")
    eval_frame["pred_lightgbm"] = lgb_preds
    eval_frame["pred_mlp"] = mlp_preds
    eval_frame["pred_cnn1d"] = cnn_preds

    frac_rows = []
    for frac in cfg.observation_fractions:
        target_cycles = (
            (eval_frame["max_cycle"] * frac)
            .round()
            .clip(lower=1)
            .astype(int)
        )
        # Ensure 100% picks exact final cycle (RUL == 0).
        if np.isclose(frac, 1.0):
            target_cycles = eval_frame["max_cycle"].astype(int)
            label = "100% (Last Cycle Sanity Check, RUL=0)"
        else:
            label = f"{int(round(frac * 100))}%"

        slice_df = eval_frame[eval_frame["cycle"] == target_cycles]
        assert len(slice_df) == len(val_units), f"Expected 1 row per val engine for {label}"

        for model_name, col in [
            ("LightGBM", "pred_lightgbm"),
            ("PyTorch MLP", "pred_mlp"),
            ("PyTorch 1D-CNN", "pred_cnn1d"),
        ]:
            m = _compute_metrics(slice_df["RUL"].to_numpy(), slice_df[col].to_numpy())
            frac_rows.append(
                {
                    "observation_point": label,
                    "fraction": frac,
                    "engines": len(slice_df),
                    "mean_actual_RUL": round(float(slice_df["RUL"].mean()), 2),
                    "model": model_name,
                    "MAE_cycles": m["MAE"],
                    "RMSE_cycles": m["RMSE"],
                }
            )

    frac_df = pd.DataFrame(frac_rows)
    frac_df.to_csv(reports_dir / "lifecycle_fractions.csv", index=False)

    # 3. RUL-stage breakdown across all validation rows.
    eval_frame["rul_stage"] = pd.cut(
        eval_frame["RUL"],
        bins=[-1, 30, 60, 100, float("inf")],
        labels=["0-30", "31-60", "61-100", "101+"],
    )
    rul_rows = []
    for stage, group in eval_frame.groupby("rul_stage", observed=False):
        actual = group["RUL"].to_numpy()
        for model_name, col in [
            ("LightGBM", "pred_lightgbm"),
            ("PyTorch MLP", "pred_mlp"),
            ("PyTorch 1D-CNN", "pred_cnn1d"),
        ]:
            m = _compute_metrics(actual, group[col].to_numpy())
            rul_rows.append(
                {
                    "rul_stage": str(stage),
                    "rows": len(group),
                    "model": model_name,
                    "MAE_cycles": m["MAE"],
                    "RMSE_cycles": m["RMSE"],
                }
            )
    rul_df = pd.DataFrame(rul_rows)
    rul_df.to_csv(reports_dir / "rul_stage_breakdown.csv", index=False)

    # 4. Generate training & validation loss curves.
    _plot_loss_curve(
        mlp_history,
        "SentinelX v2 Stage 1 — PyTorch MLP Loss Curve",
        reports_dir / "mlp_loss_curve.png",
    )
    _plot_loss_curve(
        cnn_history,
        "SentinelX v2 Stage 1 — PyTorch Causal 1D-CNN Loss Curve",
        reports_dir / "cnn1d_loss_curve.png",
    )

    summary = {
        "dataset": "FD001",
        "train_engines": manifest["train_engine_count"],
        "val_engines": manifest["val_engine_count"],
        "train_rows": manifest["train_row_count"],
        "val_rows": manifest["val_row_count"],
        "active_features": preprocessor.active_features_,
        "dropped_features": preprocessor.dropped_features_,
        "clip_negative_rul": cfg.clip_negative_rul,
        "overall_comparison": overall_rows,
        "lifecycle_fractions": frac_rows,
        "rul_stage_breakdown": rul_rows,
    }
    (reports_dir / "evaluation_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


if __name__ == "__main__":
    summary = run_stage1_evaluation()
    print("=== Overall Validation Comparison (20 Held-Out Engines) ===")
    print(pd.DataFrame(summary["overall_comparison"]).to_string(index=False))
    print("\n=== Fixed Fractional Lifetime Observation Points ===")
    print(pd.DataFrame(summary["lifecycle_fractions"]).to_string(index=False))
    print("\n=== RUL Stage Breakdown ===")
    print(pd.DataFrame(summary["rul_stage_breakdown"]).to_string(index=False))
