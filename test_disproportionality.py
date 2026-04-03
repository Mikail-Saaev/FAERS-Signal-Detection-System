"""
tests/test_disproportionality.py
──────────────────────────────────
Unit tests for PRR, ROR and IC calculations.

Run with:
    pytest tests/ -v
"""

import math
import pytest
import numpy as np
import pandas as pd

from src.signals.disproportionality import (
    ContingencyTable,
    compute_signals,
    _prr,
    _ror,
    _ic,
)


# ──────────────────────────────────────────────────────────────────
# ContingencyTable
# ──────────────────────────────────────────────────────────────────

class TestContingencyTable:
    def test_totals(self):
        t = ContingencyTable(a=10, b=90, c=20, d=880)
        assert t.n       == 1000
        assert t.n_drug  == 100
        assert t.n_event == 30

    def test_zero_cells(self):
        t = ContingencyTable(a=0, b=100, c=50, d=850)
        assert t.a == 0


# ──────────────────────────────────────────────────────────────────
# PRR
# ──────────────────────────────────────────────────────────────────

class TestPRR:
    def test_no_association(self):
        """PRR ≈ 1 when the reaction rate is equal in drug and non-drug."""
        # 10 % rate in both groups → PRR ≈ 1
        t    = ContingencyTable(a=10, b=90, c=100, d=900)
        prr, lo, hi, chi2 = _prr(t)
        assert abs(prr - 1.0) < 0.05
        assert lo < 1.0 < hi

    def test_strong_signal(self):
        """PRR well above 2 when the reaction is much more common in drug group."""
        # Drug: 40 % rate; others: 5 % rate → PRR ≈ 8
        t    = ContingencyTable(a=40, b=60, c=50, d=950)
        prr, lo, hi, chi2 = _prr(t)
        assert prr > 2.0
        assert lo  > 1.0
        assert chi2 > 3.84, "Should be statistically significant"

    def test_zero_a_returns_nan(self):
        t    = ContingencyTable(a=0, b=100, c=50, d=850)
        prr, lo, hi, chi2 = _prr(t)
        assert math.isnan(prr)

    def test_ci_bounds_ordering(self):
        t    = ContingencyTable(a=20, b=80, c=50, d=850)
        prr, lo, hi, _ = _prr(t)
        if not math.isnan(prr):
            assert lo < prr < hi

    def test_prr_symmetry_of_ci(self):
        """ln(PRR) should be the midpoint of [ln(lo), ln(hi)]."""
        t   = ContingencyTable(a=30, b=70, c=60, d=840)
        prr, lo, hi, _ = _prr(t)
        if not any(math.isnan(v) for v in [prr, lo, hi]):
            mid = (math.log(lo) + math.log(hi)) / 2
            assert abs(mid - math.log(prr)) < 1e-6


# ──────────────────────────────────────────────────────────────────
# ROR
# ──────────────────────────────────────────────────────────────────

class TestROR:
    def test_no_association(self):
        t     = ContingencyTable(a=10, b=90, c=100, d=800)
        ror, lo, hi = _ror(t)
        assert 0.5 < ror < 2.0
        assert lo < ror < hi

    def test_strong_signal(self):
        t     = ContingencyTable(a=50, b=50, c=50, d=850)
        ror, lo, hi = _ror(t)
        assert ror > 1.0
        assert lo  > 1.0, "Lower CI should be > 1 for a clear signal"

    def test_zero_cell_returns_nan(self):
        t     = ContingencyTable(a=0, b=100, c=50, d=850)
        ror, lo, hi = _ror(t)
        assert math.isnan(ror)

    def test_ror_geq_1_when_a_high(self):
        """ROR ≥ 1 when a is disproportionately high."""
        t     = ContingencyTable(a=200, b=50, c=100, d=650)
        ror, _, _ = _ror(t)
        assert ror > 1.0


# ──────────────────────────────────────────────────────────────────
# IC
# ──────────────────────────────────────────────────────────────────

class TestIC:
    def test_no_association_ic_near_zero(self):
        """If observed ≈ expected, IC ≈ 0."""
        t     = ContingencyTable(a=10, b=990, c=100, d=8900)
        ic, lo = _ic(t)
        assert abs(ic) < 1.0  # loose check, depends on shrinkage

    def test_positive_signal_ic_positive(self):
        """Clear disproportionality → IC > 0."""
        t     = ContingencyTable(a=200, b=800, c=50, d=4950)
        ic, lo = _ic(t)
        assert ic > 0

    def test_ic_lower_bound_leq_ic(self):
        t     = ContingencyTable(a=50, b=450, c=100, d=4400)
        ic, lo = _ic(t)
        if not any(math.isnan(v) for v in [ic, lo]):
            assert lo <= ic

    def test_zero_denominator_returns_nan(self):
        t     = ContingencyTable(a=0, b=0, c=0, d=0)
        ic, lo = _ic(t)
        assert math.isnan(ic)


# ──────────────────────────────────────────────────────────────────
# compute_signals (integration)
# ──────────────────────────────────────────────────────────────────

class TestComputeSignals:
    """Integration tests using a small synthetic DataFrame."""

    @pytest.fixture
    def synthetic_data(self):
        """
        Creates a minimal DataFrame where DRUG_X has a clear
        over-representation of REACTION_A compared to the background.
        """
        # 200 reports for DRUG_X — 80 include REACTION_A (signal)
        drug_rows = []
        for i in range(80):
            drug_rows.append({
                "report_id":       f"D{i:04d}",
                "drug_name":       "DRUG X",
                "drug_name_norm":  "DRUG X",
                "reaction":        "REACTION A",
                "is_serious":      1,
                "receive_date":    pd.Timestamp("2020-06-01"),
                "year":            2020,
                "serious":         1,
                "patient_sex":     1,
                "patient_age_group": 5,
            })
        for i in range(120):
            drug_rows.append({
                "report_id":       f"D{i+80:04d}",
                "drug_name":       "DRUG X",
                "drug_name_norm":  "DRUG X",
                "reaction":        "NAUSEA",
                "is_serious":      0,
                "receive_date":    pd.Timestamp("2020-06-01"),
                "year":            2020,
                "serious":         2,
                "patient_sex":     2,
                "patient_age_group": 5,
            })

        # 1 000 background reports — only 20 include REACTION_A
        bg_rows = []
        for i in range(20):
            bg_rows.append({
                "report_id":       f"BG{i:05d}",
                "drug_name":       "OTHER DRUG",
                "drug_name_norm":  "OTHER DRUG",
                "reaction":        "REACTION A",
                "is_serious":      1,
                "receive_date":    pd.Timestamp("2020-06-01"),
                "year":            2020,
                "serious":         1,
                "patient_sex":     1,
                "patient_age_group": 5,
            })
        for i in range(980):
            bg_rows.append({
                "report_id":       f"BG{i+20:05d}",
                "drug_name":       "OTHER DRUG",
                "drug_name_norm":  "OTHER DRUG",
                "reaction":        "NAUSEA",
                "is_serious":      0,
                "receive_date":    pd.Timestamp("2020-06-01"),
                "year":            2020,
                "serious":         2,
                "patient_sex":     2,
                "patient_age_group": 5,
            })

        drug_df = pd.DataFrame(drug_rows)
        bg_df   = pd.DataFrame(bg_rows)
        return drug_df, bg_df

    def test_signal_detected_for_reaction_a(self, synthetic_data):
        drug_df, bg_df = synthetic_data
        out = compute_signals(
            drug_df    = drug_df,
            bg_df      = bg_df,
            drug_name  = "DRUG X",
            min_cases  = 3,
            prr_thresh = 2.0,
            chi2_thresh= 3.84,
        )
        assert not out.empty, "Signals DataFrame should not be empty"
        sig = out[out["event"] == "REACTION A"]
        assert len(sig) == 1, "REACTION A should appear in results"
        assert sig.iloc[0]["is_signal"] is True or sig.iloc[0]["is_signal"] == True

    def test_prr_above_threshold(self, synthetic_data):
        drug_df, bg_df = synthetic_data
        out = compute_signals(drug_df, bg_df, "DRUG X", min_cases=3)
        sig = out[out["event"] == "REACTION A"]
        if not sig.empty and sig.iloc[0]["prr"] is not None:
            assert sig.iloc[0]["prr"] > 2.0

    def test_output_columns_present(self, synthetic_data):
        drug_df, bg_df = synthetic_data
        out = compute_signals(drug_df, bg_df, "DRUG X", min_cases=3)
        expected_cols = [
            "drug", "event", "n_de", "prr", "prr_ci_lo", "prr_ci_hi",
            "chi2", "ror", "ror_ci_lo", "ror_ci_hi", "ic", "ic_ci_lo",
            "is_signal", "signal_methods",
        ]
        for col in expected_cols:
            assert col in out.columns, f"Missing column: {col}"

    def test_min_cases_filter(self, synthetic_data):
        drug_df, bg_df = synthetic_data
        # With min_cases=500 nothing should survive
        out = compute_signals(drug_df, bg_df, "DRUG X", min_cases=500)
        assert out.empty or len(out) == 0

    def test_unknown_drug_returns_empty(self, synthetic_data):
        drug_df, bg_df = synthetic_data
        out = compute_signals(drug_df, bg_df, "NONEXISTENT DRUG", min_cases=3)
        assert out.empty
