"""Tests for PyTorch MLP, Causal 1D-CNN, LightGBM shapes, causality, and save/load."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMRegressor

from src.v2.config import EXPECTED_COLUMNS
from src.v2.features import Stage1Preprocessor
from src.v2.models import (
    CausalCNN1D,
    MLPRegressor,
    load_torch_artifact,
    postprocess_rul_predictions,
    predict_torch,
    save_torch_artifact,
    set_global_seeds,
)


def test_mlp_output_shape_and_dynamic_input_dim():
    for input_dim in (5, 12, 18):
        model = MLPRegressor(input_dim=input_dim)
        model.eval()
        x = torch.randn(7, input_dim)
        out = model(x)
        assert out.shape == (7, 1)
        assert torch.isfinite(out).all()


def test_cnn1d_output_shape_dynamic_input_dim_and_temporal_causality():
    for input_dim in (5, 12, 18):
        model = CausalCNN1D(input_dim=input_dim, channels=32, kernel_size=3, head_dim=16)
        model.eval()
        x = torch.randn(4, input_dim, 30)
        out = model(x)
        assert out.shape == (4, 1)
        assert torch.isfinite(out).all()

    # Verify conv layers inside backbone[:-2] are strictly causal along time.
    model = CausalCNN1D(input_dim=6, channels=16, kernel_size=3, head_dim=8)
    model.eval()
    conv_stack = model.backbone[:-2]
    x_a = torch.randn(2, 6, 30)
    x_b = x_a.clone()
    x_b[:, :, 15:] += 50.0  # Mutate future timesteps >= 15
    with torch.no_grad():
        feat_a = conv_stack(x_a)
        feat_b = conv_stack(x_b)
    torch.testing.assert_close(feat_a[:, :, :15], feat_b[:, :, :15], atol=1e-6, rtol=1e-6)


def test_postprocessing_clips_negative_rul_consistently():
    raw = np.array([-12.5, -0.001, 0.0, 42.3], dtype=np.float32)
    clipped = postprocess_rul_predictions(raw, clip_negative=True)
    np.testing.assert_allclose(clipped, np.array([0.0, 0.0, 0.0, 42.3], dtype=np.float32))


def test_torch_and_lightgbm_save_load_determinism(tmp_path):
    set_global_seeds(42)
    features = [f"feat_{i}" for i in range(9)]

    mlp = MLPRegressor(input_dim=len(features))
    mlp.eval()
    x_tab = np.random.default_rng(7).normal(size=(6, len(features))).astype(np.float32)
    preds_before = predict_torch(mlp, x_tab, clip_negative=True)

    mlp_dir = tmp_path / "mlp"
    save_torch_artifact(
        model=mlp,
        model_dir=mlp_dir,
        model_type="MLPRegressor",
        model_kwargs={"input_dim": len(features), "hidden_dims": (64, 32), "dropout": 0.1},
        features=features,
        training_config={"seed": 42},
        history={"best_epoch": 1},
    )
    mlp_loaded, _, mlp_feats = load_torch_artifact(mlp_dir)
    preds_after = predict_torch(mlp_loaded, x_tab, clip_negative=True)
    assert mlp_feats == features
    np.testing.assert_allclose(preds_before, preds_after, atol=1e-6)

    cnn = CausalCNN1D(input_dim=len(features), channels=32, kernel_size=3, head_dim=16)
    cnn.eval()
    x_seq = np.random.default_rng(9).normal(size=(6, len(features), 30)).astype(np.float32)
    cnn_before = predict_torch(cnn, x_seq, clip_negative=True)

    cnn_dir = tmp_path / "cnn1d"
    save_torch_artifact(
        model=cnn,
        model_dir=cnn_dir,
        model_type="CausalCNN1D",
        model_kwargs={"input_dim": len(features), "channels": 32, "kernel_size": 3, "head_dim": 16},
        features=features,
        training_config={"seed": 42},
        history={"best_epoch": 1},
    )
    cnn_loaded, _, cnn_feats = load_torch_artifact(cnn_dir)
    cnn_after = predict_torch(cnn_loaded, x_seq, clip_negative=True)
    assert cnn_feats == features
    np.testing.assert_allclose(cnn_before, cnn_after, atol=1e-6)

    # Preprocessor + LightGBM round-trip determinism
    rng = np.random.default_rng(11)
    rows = []
    for unit in (1, 2, 3):
        for cyc in range(1, 15):
            row = {"unit": unit, "cycle": cyc, "setting_1": float(rng.normal()), "setting_2": float(rng.normal()), "setting_3": 100.0}
            for s in range(1, 22):
                row[f"sensor_{s}"] = 14.62 if s == 5 else float(rng.normal(100.0, 2.0))
            rows.append(row)
    df = pd.DataFrame(rows, columns=EXPECTED_COLUMNS)
    y = rng.uniform(0, 100, size=len(df)).astype(np.float32)

    preproc = Stage1Preprocessor().fit(df)
    X_unscaled = preproc.transform_unscaled(df)
    lgb = LGBMRegressor(n_estimators=20, random_state=42, verbosity=-1, n_jobs=2).fit(X_unscaled, y)

    preproc.save(tmp_path / "preproc.joblib")
    joblib.dump({"model": lgb, "features": preproc.active_features_}, tmp_path / "lgb.joblib")

    reloaded_preproc = Stage1Preprocessor.load(tmp_path / "preproc.joblib")
    reloaded_lgb = joblib.load(tmp_path / "lgb.joblib")
    assert reloaded_preproc.active_features_ == reloaded_lgb["features"]
    np.testing.assert_allclose(
        lgb.predict(X_unscaled),
        reloaded_lgb["model"].predict(reloaded_preproc.transform_unscaled(df)),
        atol=1e-7,
    )
