"""Tests for Stage 1 FD001 data loading, validation, splitting, and constant-feature handling."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.v2.config import DATA_DIR, EXPECTED_COLUMNS
from src.v2.data import (
    load_fd001_training,
    split_train_validation_engines,
    validate_cmapss_dataframe,
)
from src.v2.features import ConstantFeatureFilter, Stage1Preprocessor


def _make_synthetic_df(units=(1, 2, 3, 4, 5), cycles_per_unit=12) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    rows = []
    for unit in units:
        for cycle in range(1, cycles_per_unit + 1):
            row = {
                "unit": unit,
                "cycle": cycle,
                "setting_1": float(rng.normal(0.0, 0.002)),
                "setting_2": float(rng.normal(0.0, 0.0003)),
                "setting_3": 100.0,  # exact constant
            }
            for s in range(1, 22):
                if s == 5:
                    # Simulate IEEE-754 constant value (14.62)
                    row[f"sensor_{s}"] = 14.62
                elif s == 10:
                    row[f"sensor_{s}"] = 1.3
                else:
                    row[f"sensor_{s}"] = float(rng.normal(500.0 + s, 1.5))
            rows.append(row)
    df = pd.DataFrame(rows, columns=EXPECTED_COLUMNS)
    max_c = df.groupby("unit")["cycle"].transform("max")
    df["RUL"] = (max_c - df["cycle"]).astype(np.float32)
    return df


def _assert_engine_split(df):
    train_df, val_df, manifest = split_train_validation_engines(
        df, val_size=0.2, random_state=42
    )

    train_units = set(train_df["unit"].unique())
    val_units = set(val_df["unit"].unique())

    assert train_units.isdisjoint(val_units)
    assert len(train_units) == manifest["train_engine_count"] == 80
    assert len(val_units) == manifest["val_engine_count"] == 20
    assert sorted(train_units) == manifest["train_units"]
    assert sorted(val_units) == manifest["val_units"]
    assert len(train_df) + len(val_df) == len(df)
    assert manifest["official_test_accessed"] is False
    # Every original (engine, cycle) appears in exactly one partition.
    pd.testing.assert_frame_equal(
        pd.concat([train_df, val_df]).sort_values(["unit", "cycle"]).reset_index(drop=True),
        df.sort_values(["unit", "cycle"]).reset_index(drop=True),
    )


def test_engine_level_split_isolation(tmp_path):
    # Exercise the real loader and group split with a temporary synthetic file.
    # The fixture is not a substitute for FD001 evaluation.
    synthetic = _make_synthetic_df(units=range(1, 101), cycles_per_unit=4)
    synthetic[EXPECTED_COLUMNS].to_csv(
        tmp_path / "train_FD001.txt", sep=" ", header=False, index=False
    )
    df = load_fd001_training(data_dir=tmp_path)
    np.testing.assert_array_equal(df["RUL"].to_numpy(), synthetic["RUL"].to_numpy())
    _assert_engine_split(df)


@pytest.mark.skipif(
    not (DATA_DIR / "train_FD001.txt").is_file(),
    reason="FD001 training dataset required for real engine split integration test.",
)
def test_real_fd001_engine_level_split_isolation():
    _assert_engine_split(load_fd001_training())


def test_constant_feature_handling_derives_active_features_dynamically():
    df = _make_synthetic_df(units=(1, 2, 3, 4, 5), cycles_per_unit=10)
    train_df = df[df["unit"].isin([1, 2, 3])].copy()
    val_df = df[df["unit"].isin([4, 5])].copy()

    # Corrupt a constant column only in validation; filter must inspect train only.
    val_df.loc[val_df.index[0], "sensor_5"] = 999.0

    filt = ConstantFeatureFilter(std_threshold=1e-9).fit(train_df)
    assert "setting_3" in filt.dropped_features_
    assert "sensor_5" in filt.dropped_features_
    assert "sensor_10" in filt.dropped_features_
    assert "cycle" in filt.active_features_
    assert set(filt.active_features_).isdisjoint(set(filt.dropped_features_))

    # Transform validation without re-fitting, despite its corrupted constant.
    assert "sensor_5" not in filt.transform(val_df).columns
    assert list(filt.transform(val_df).columns) == filt.active_features_


@pytest.mark.skipif(
    not (DATA_DIR / "train_FD001.txt").is_file(),
    reason="FD001 training dataset required for real constant-feature integration test.",
)
def test_real_fd001_constant_feature_handling():
    # Retain all original real-data checks when the local file is present.
    real_df = load_fd001_training()
    real_train, _, _ = split_train_validation_engines(real_df, val_size=0.2, random_state=42)
    preproc = Stage1Preprocessor().fit(real_train)
    for const_col in ["setting_3", "sensor_1", "sensor_5", "sensor_10", "sensor_16", "sensor_18", "sensor_19"]:
        assert const_col in preproc.dropped_features_
        assert const_col not in preproc.active_features_


def test_missing_and_invalid_values_raise():
    base = _make_synthetic_df(units=(1, 2), cycles_per_unit=5)

    # Missing column
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_cmapss_dataframe(base.drop(columns=["sensor_4"]))

    # NaN value
    nan_df = base.copy()
    nan_df.loc[2, "sensor_2"] = np.nan
    with pytest.raises(ValueError, match="Non-finite"):
        validate_cmapss_dataframe(nan_df)

    # Inf value
    inf_df = base.copy()
    inf_df.loc[1, "sensor_3"] = np.inf
    with pytest.raises(ValueError, match="Non-finite"):
        validate_cmapss_dataframe(inf_df)

    # Invalid cycle <= 0
    bad_cycle = base.copy()
    bad_cycle.loc[0, "cycle"] = 0
    with pytest.raises(ValueError, match="Cycle numbers"):
        validate_cmapss_dataframe(bad_cycle)

    # Duplicate cycle within engine
    dup_cycle = base.copy()
    dup_cycle.loc[1, "cycle"] = 1
    with pytest.raises(ValueError, match="Duplicate or non-increasing cycles"):
        validate_cmapss_dataframe(dup_cycle)

    # Preprocessor rejects NaN/Inf at transform time
    preproc = Stage1Preprocessor().fit(base)
    with pytest.raises(ValueError, match="Non-finite"):
        preproc.transform_tabular(nan_df)
