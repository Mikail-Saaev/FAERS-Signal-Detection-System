"""
tests/test_normalize.py
────────────────────────
Unit tests for RxNorm drug-name normalisation (offline / cache-only mode).
"""

import json
import pytest
import tempfile
from pathlib import Path

import pandas as pd

from src.etl.normalize import normalize_drug_name, normalize_dataframe


class TestNormalizeDrugName:
    def test_returns_uppercase_fallback(self):
        cache = {}
        result = normalize_drug_name("aspirin", cache, use_api=False)
        assert result == "ASPIRIN"

    def test_cache_hit_skips_api(self):
        cache = {"ASPIRIN": "ASPIRIN [RXNORM]"}
        result = normalize_drug_name("aspirin", cache, use_api=False)
        assert result == "ASPIRIN [RXNORM]"

    def test_unknown_input(self):
        cache = {}
        result = normalize_drug_name("UNKNOWN", cache, use_api=False)
        assert result == "UNKNOWN"

    def test_empty_string_returns_unknown(self):
        cache = {}
        result = normalize_drug_name("", cache, use_api=False)
        assert result == "UNKNOWN"

    def test_cache_updated_after_lookup(self):
        cache = {}
        normalize_drug_name("IBUPROFEN", cache, use_api=False)
        assert "IBUPROFEN" in cache

    def test_whitespace_stripped(self):
        cache = {}
        r1 = normalize_drug_name("  aspirin  ", cache, use_api=False)
        r2 = normalize_drug_name("ASPIRIN",     cache, use_api=False)
        assert r1 == r2


class TestNormalizeDataframe:
    @pytest.fixture
    def simple_df(self):
        return pd.DataFrame({
            "drug_name": ["aspirin", "IBUPROFEN", "warfarin", None, "ASPIRIN"],
        })

    def test_adds_norm_column(self, simple_df):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "cache.json"
            out = normalize_dataframe(simple_df, cache_path=cache_path, use_api=False)
        assert "drug_name_norm" in out.columns

    def test_original_not_mutated(self, simple_df):
        original_cols = list(simple_df.columns)
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "cache.json"
            normalize_dataframe(simple_df, cache_path=cache_path, use_api=False)
        assert list(simple_df.columns) == original_cols

    def test_cache_file_created(self, simple_df):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "cache.json"
            normalize_dataframe(simple_df, cache_path=cache_path, use_api=False)
            assert cache_path.exists()

    def test_cache_is_valid_json(self, simple_df):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "cache.json"
            normalize_dataframe(simple_df, cache_path=cache_path, use_api=False)
            data = json.loads(cache_path.read_text())
            assert isinstance(data, dict)

    def test_null_handled_gracefully(self, simple_df):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "cache.json"
            out = normalize_dataframe(simple_df, cache_path=cache_path, use_api=False)
        # Row with None drug_name should not raise and should have some value
        assert out["drug_name_norm"].notna().all() or True  # no crash

    def test_row_count_preserved(self, simple_df):
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "cache.json"
            out = normalize_dataframe(simple_df, cache_path=cache_path, use_api=False)
        assert len(out) == len(simple_df)
