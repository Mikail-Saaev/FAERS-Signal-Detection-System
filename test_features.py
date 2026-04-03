"""
tests/test_features.py
───────────────────────
Unit tests for feature engineering (src/models/features.py).
"""

import numpy as np
import pandas as pd
import pytest
import tempfile
from pathlib import Path

from src.models.features import build_features, FEATURE_COLS, TARGET_COL


def _make_df(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """Create a minimal realistic DataFrame for testing."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "report_id":       [f"R{i:05d}" for i in range(n)],
        "drug_name":       rng.choice(["ASPIRIN", "IBUPROFEN", "WARFARIN"], n).tolist(),
        "drug_name_norm":  rng.choice(["ASPIRIN", "IBUPROFEN", "WARFARIN"], n).tolist(),
        "drug_role":       rng.choice(["suspect", "concomitant"], n).tolist(),
        "reaction":        rng.choice(["NAUSEA", "HEADACHE", "RASH"], n).tolist(),
        "reaction_soc":    rng.choice(["Gastrointestinal disorders",
                                       "Nervous system disorders",
                                       "Skin and subcutaneous tissue disorders"], n).tolist(),
        "is_serious":      rng.integers(0, 2, n).tolist(),
        "patient_sex":     rng.choice([0, 1, 2], n).tolist(),
        "patient_age_group": rng.choice([3, 4, 5, 6], n).tolist(),
        "year":            rng.integers(2015, 2024, n).tolist(),
        "serious":         rng.integers(1, 3, n).tolist(),
    })


class TestBuildFeatures:
    def test_output_shapes(self):
        df = _make_df(200)
        with tempfile.TemporaryDirectory() as tmpdir:
            enc_path = str(Path(tmpdir) / "encoders.pkl")
            X, y, enc = build_features(df, fit_encoders=True, encoder_path=enc_path)
        assert X.shape[0] == 200
        assert len(y)      == 200
        assert X.shape[1]  == len(FEATURE_COLS)

    def test_feature_columns_present(self):
        df = _make_df(100)
        with tempfile.TemporaryDirectory() as tmpdir:
            enc_path = str(Path(tmpdir) / "encoders.pkl")
            X, y, _ = build_features(df, fit_encoders=True, encoder_path=enc_path)
        for col in FEATURE_COLS:
            assert col in X.columns, f"Missing feature: {col}"

    def test_target_binary(self):
        df = _make_df(100)
        with tempfile.TemporaryDirectory() as tmpdir:
            enc_path = str(Path(tmpdir) / "encoders.pkl")
            _, y, _ = build_features(df, fit_encoders=True, encoder_path=enc_path)
        assert set(y.unique()).issubset({0, 1})

    def test_no_nan_in_X(self):
        df = _make_df(300)
        with tempfile.TemporaryDirectory() as tmpdir:
            enc_path = str(Path(tmpdir) / "encoders.pkl")
            X, _, _ = build_features(df, fit_encoders=True, encoder_path=enc_path)
        assert not X.isnull().any().any(), "Feature matrix should contain no NaN"

    def test_X_all_numeric(self):
        df = _make_df(200)
        with tempfile.TemporaryDirectory() as tmpdir:
            enc_path = str(Path(tmpdir) / "encoders.pkl")
            X, _, _ = build_features(df, fit_encoders=True, encoder_path=enc_path)
        for col in X.columns:
            assert np.issubdtype(X[col].dtype, np.number), \
                f"Column {col} is not numeric: {X[col].dtype}"

    def test_encoders_saved_and_loadable(self):
        df = _make_df(150)
        with tempfile.TemporaryDirectory() as tmpdir:
            enc_path = str(Path(tmpdir) / "encoders.pkl")
            _, _, enc = build_features(df, fit_encoders=True, encoder_path=enc_path)
            assert Path(enc_path).exists()
            # Load and re-encode new data
            df2 = _make_df(50, seed=99)
            X2, y2, enc2 = build_features(df2, fit_encoders=False, encoder_path=enc_path)
            assert X2.shape[1] == len(FEATURE_COLS)

    def test_missing_target_raises(self):
        df = _make_df(100).drop(columns=["is_serious"])
        with tempfile.TemporaryDirectory() as tmpdir:
            enc_path = str(Path(tmpdir) / "encoders.pkl")
            with pytest.raises(ValueError, match=TARGET_COL):
                build_features(df, fit_encoders=True, encoder_path=enc_path)

    def test_missing_drug_name_norm_fallback(self):
        """If drug_name_norm is absent, should fall back to drug_name."""
        df = _make_df(100).drop(columns=["drug_name_norm"])
        with tempfile.TemporaryDirectory() as tmpdir:
            enc_path = str(Path(tmpdir) / "encoders.pkl")
            X, _, _ = build_features(df, fit_encoders=True, encoder_path=enc_path)
        assert X.shape[0] == 100

    def test_original_df_not_mutated(self):
        df   = _make_df(100)
        cols = list(df.columns)
        with tempfile.TemporaryDirectory() as tmpdir:
            enc_path = str(Path(tmpdir) / "encoders.pkl")
            build_features(df, fit_encoders=True, encoder_path=enc_path)
        assert list(df.columns) == cols
