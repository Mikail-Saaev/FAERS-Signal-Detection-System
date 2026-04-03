"""
conftest.py
────────────
Shared pytest fixtures for the FAERS Signal Detection test suite.
"""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="session")
def minimal_faers_df():
    """
    Minimal FAERS-like DataFrame (100 rows) reused across test modules.
    Contains both drug and background rows, with a seeded signal.
    """
    rng = np.random.default_rng(0)
    n   = 100

    return pd.DataFrame({
        "report_id":       [f"R{i:05d}" for i in range(n)],
        "drug_name":       rng.choice(["ASPIRIN", "IBUPROFEN"], n).tolist(),
        "drug_name_norm":  rng.choice(["ASPIRIN", "IBUPROFEN"], n).tolist(),
        "drug_role":       rng.choice(["suspect", "concomitant"], n).tolist(),
        "reaction":        rng.choice(["NAUSEA", "HEADACHE", "RASH",
                                       "MYOCARDIAL INFARCTION"], n).tolist(),
        "reaction_soc":    rng.choice(["Gastrointestinal disorders",
                                       "Nervous system disorders",
                                       "Cardiac disorders"], n).tolist(),
        "is_serious":      rng.integers(0, 2, n).tolist(),
        "serious":         rng.integers(1, 3, n).tolist(),
        "serious_death":   rng.integers(0, 2, n).tolist(),
        "serious_hosp":    rng.integers(0, 2, n).tolist(),
        "serious_life_threat": rng.integers(0, 2, n).tolist(),
        "serious_disability":  rng.integers(0, 2, n).tolist(),
        "serious_other":       rng.integers(0, 2, n).tolist(),
        "patient_sex":         rng.choice([1, 2], n).tolist(),
        "patient_age_group":   rng.choice([5, 6], n).tolist(),
        "patient_age":         rng.integers(18, 80, n).tolist(),
        "year":                rng.integers(2018, 2024, n).tolist(),
        "receive_date":        [pd.Timestamp("2020-01-01")] * n,
        "reaction_outcome":    rng.integers(1, 7, n).tolist(),
    })
