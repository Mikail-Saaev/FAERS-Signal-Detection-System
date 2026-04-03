"""
tests/test_meddra.py
─────────────────────
Unit tests for MedDRA PT → SOC mapping.
"""

import pandas as pd
import pytest

from src.meddra.mapping import pt_to_soc, add_soc_column, soc_categories

_UNKNOWN = "Other / Not Mapped"


class TestPtToSoc:
    def test_known_cardiac_term(self):
        assert pt_to_soc("MYOCARDIAL INFARCTION") == "Cardiac disorders"

    def test_case_insensitive(self):
        assert pt_to_soc("myocardial infarction") == "Cardiac disorders"
        assert pt_to_soc("Myocardial Infarction") == "Cardiac disorders"

    def test_known_gi_term(self):
        assert pt_to_soc("NAUSEA") == "Gastrointestinal disorders"

    def test_known_neuro_term(self):
        assert pt_to_soc("HEADACHE") == "Nervous system disorders"

    def test_known_hepato_term(self):
        assert pt_to_soc("HEPATITIS") == "Hepatobiliary disorders"

    def test_known_respiratory_term(self):
        assert pt_to_soc("DYSPNOEA") == "Respiratory, thoracic and mediastinal disorders"
        assert pt_to_soc("DYSPNEA")  == "Respiratory, thoracic and mediastinal disorders"

    def test_unknown_term_returns_default(self):
        assert pt_to_soc("COMPLETELY MADE UP TERM XYZ") == _UNKNOWN

    def test_empty_string_returns_default(self):
        assert pt_to_soc("") == _UNKNOWN

    def test_whitespace_stripped(self):
        assert pt_to_soc("  NAUSEA  ") == "Gastrointestinal disorders"

    def test_us_british_variants(self):
        """Both British and American spellings should map to the same SOC."""
        assert pt_to_soc("ANAEMIA") == pt_to_soc("ANEMIA")
        assert pt_to_soc("HAEMORRHAGE") == pt_to_soc("HEMORRHAGE")


class TestAddSocColumn:
    @pytest.fixture
    def simple_df(self):
        return pd.DataFrame({
            "reaction": [
                "MYOCARDIAL INFARCTION",
                "NAUSEA",
                "HEADACHE",
                "NONEXISTENT REACTION",
                None,
            ]
        })

    def test_column_created(self, simple_df):
        out = add_soc_column(simple_df)
        assert "reaction_soc" in out.columns

    def test_correct_mapping(self, simple_df):
        out = add_soc_column(simple_df)
        assert out.loc[0, "reaction_soc"] == "Cardiac disorders"
        assert out.loc[1, "reaction_soc"] == "Gastrointestinal disorders"
        assert out.loc[2, "reaction_soc"] == "Nervous system disorders"

    def test_unknown_maps_to_default(self, simple_df):
        out = add_soc_column(simple_df)
        assert out.loc[3, "reaction_soc"] == _UNKNOWN

    def test_null_reaction_handled(self, simple_df):
        out = add_soc_column(simple_df)
        # Should not raise; None → empty string → _UNKNOWN
        assert out.loc[4, "reaction_soc"] == _UNKNOWN

    def test_original_df_not_mutated(self, simple_df):
        original_cols = list(simple_df.columns)
        add_soc_column(simple_df)
        assert list(simple_df.columns) == original_cols

    def test_custom_column_names(self):
        df = pd.DataFrame({"rxn": ["NAUSEA", "RASH"]})
        out = add_soc_column(df, reaction_col="rxn", soc_col="soc")
        assert "soc" in out.columns
        assert out.loc[0, "soc"] == "Gastrointestinal disorders"


class TestSocCategories:
    def test_returns_list(self):
        cats = soc_categories()
        assert isinstance(cats, list)
        assert len(cats) > 5

    def test_known_categories_present(self):
        cats = soc_categories()
        assert "Cardiac disorders"         in cats
        assert "Nervous system disorders"  in cats
        assert "Hepatobiliary disorders"   in cats

    def test_sorted(self):
        cats = soc_categories()
        assert cats == sorted(cats)
