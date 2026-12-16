"""Tests for feature ordering, causal temporal windows, and short-trajectory padding."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.v2.config import EXPECTED_COLUMNS
from src.v2.features import Stage1Preprocessor, build_causal_windows


def _make_engine_df(unit_lengths: dict[int, int]) -> pd.DataFrame:
    rows = []
    for unit, length in unit_lengths.items():
        for cycle in range(1, length + 1):
            row = {
                "unit": unit,
                "cycle": cycle,
                "setting_1": float(unit * 0.1 + cycle * 0.01),
                "setting_2": float(cycle * 0.001),
                "setting_3": 100.0,
            }
            for s in range(1, 22):
                row[f"sensor_{s}"] = float(unit * 100 + s + cycle * 0.5)
            rows.append(row)
    return pd.DataFrame(rows, columns=EXPECTED_COLUMNS)


def test_feature_ordering_is_preserved_across_column_permutations():
    df = _make_engine_df({1: 15, 2: 12})
    preproc = Stage1Preprocessor().fit(df)

    shuffled_cols = list(reversed(df.columns.tolist()))
    shuffled_df = df[shuffled_cols].copy()

    x_orig = preproc.transform_tabular(df)
    x_shuf = preproc.transform_tabular(shuffled_df)

    np.testing.assert_allclose(x_orig, x_shuf, atol=1e-7)
    assert x_orig.shape[1] == len(preproc.active_features_)


def test_causal_sequence_construction_no_future_leakage_and_no_cross_engine_bleed():
    df = _make_engine_df({1: 35, 2: 10})
    preproc = Stage1Preprocessor(window_size=30).fit(df)
    X_scaled = preproc.transform_tabular(df)
    windows_base = build_causal_windows(df, X_scaled, window_size=30)

    # Mutate future cycles (> 15) of engine 1 and all cycles of engine 2.
    df_mutated = df.copy()
    mask_future_u1 = (df_mutated["unit"] == 1) & (df_mutated["cycle"] > 15)
    mask_u2 = df_mutated["unit"] == 2
    df_mutated.loc[mask_future_u1 | mask_u2, "sensor_2"] += 500.0

    X_mutated = preproc.transform_tabular(df_mutated)
    windows_mutated = build_causal_windows(df_mutated, X_mutated, window_size=30)

    # First 15 rows of engine 1 (cycles 1..15) must remain bit-for-bit identical.
    np.testing.assert_array_equal(windows_base[:15], windows_mutated[:15])

    # Engine 2 row 0 (cycle 1) must only contain Engine 2 cycle 1 values, never Engine 1 tail.
    u2_start = 35
    expected_u2_c1 = np.repeat(X_scaled[u2_start : u2_start + 1].T, 30, axis=1)
    np.testing.assert_allclose(windows_base[u2_start], expected_u2_c1, atol=1e-7)


def test_short_trajectory_left_edge_padding():
    # Engines shorter than window_size=30 (lengths 1, 5, 19)
    df = _make_engine_df({10: 1, 20: 5, 30: 19})
    preproc = Stage1Preprocessor(window_size=30).fit(df)
    X_scaled = preproc.transform_tabular(df)
    windows = build_causal_windows(df, X_scaled, window_size=30)

    assert windows.shape == (1 + 5 + 19, len(preproc.active_features_), 30)

    # Engine 10 (length 1): all 30 timesteps equal earliest observation.
    np.testing.assert_allclose(
        windows[0],
        np.repeat(X_scaled[0:1].T, 30, axis=1),
        atol=1e-7,
    )

    # Engine 20 at cycle 3 (index 1 + 2 = 3): 27 left-padded copies of cycle 1, then cycles 1,2,3.
    u20_c1 = X_scaled[1]
    u20_c2 = X_scaled[2]
    u20_c3 = X_scaled[3]
    win_u20_c3 = windows[3]  # (F, 30)
    for t in range(28):
        np.testing.assert_allclose(win_u20_c3[:, t], u20_c1, atol=1e-7)
    np.testing.assert_allclose(win_u20_c3[:, 28], u20_c2, atol=1e-7)
    np.testing.assert_allclose(win_u20_c3[:, 29], u20_c3, atol=1e-7)


def test_build_causal_windows_rejects_unsorted_or_interleaved_units():
    df = _make_engine_df({1: 4, 2: 4})
    preproc = Stage1Preprocessor(window_size=4).fit(df)
    X_scaled = preproc.transform_tabular(df)

    bad_df = df.iloc[[0, 4, 1, 2, 3, 5, 6, 7]].copy()
    with pytest.raises(ValueError, match="grouped contiguously"):
        build_causal_windows(bad_df, X_scaled, window_size=4)
