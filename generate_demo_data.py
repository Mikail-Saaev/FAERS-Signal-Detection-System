"""
scripts/generate_demo_data.py
──────────────────────────────
Generate a realistic synthetic FAERS-like dataset so the full pipeline
can be exercised without downloading anything from the internet.

The script seeds known signal patterns into the data:
  • Drug A  →  elevated rate of "MYOCARDIAL INFARCTION"   (cardiac signal)
  • Drug B  →  elevated rate of "HEPATITIS"               (hepato signal)
  • Drug C  →  no anomalous signal (negative control)

Output
──────
  data/processed/demo_drug_a_reports.parquet
  data/processed/background_corpus.parquet
  data/processed/demo_drug_b_reports.parquet

Usage
─────
  python scripts/generate_demo_data.py
  python main.py --drug "demo drug a" --steps eda signals train --no-rxnorm
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

# Allow imports from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from src.meddra.mapping import add_soc_column

# ──────────────────────────────────────────────────────────────────
# Seed
# ──────────────────────────────────────────────────────────────────
SEED = 42
rng  = np.random.default_rng(SEED)
random.seed(SEED)

# ──────────────────────────────────────────────────────────────────
# Vocabulary pools
# ──────────────────────────────────────────────────────────────────

BACKGROUND_DRUGS = [
    "IBUPROFEN", "PARACETAMOL", "LISINOPRIL", "METFORMIN", "ATORVASTATIN",
    "AMLODIPINE", "OMEPRAZOLE", "AMOXICILLIN", "CLOPIDOGREL", "WARFARIN",
    "SIMVASTATIN", "RAMIPRIL", "FUROSEMIDE", "SALBUTAMOL", "PREDNISOLONE",
    "LEVOTHYROXINE", "ALLOPURINOL", "BISOPROLOL", "LOSARTAN", "GABAPENTIN",
    "SERTRALINE", "FLUOXETINE", "DIAZEPAM", "DOXYCYCLINE", "CIPROFLOXACIN",
]

COMMON_REACTIONS = [
    "NAUSEA", "HEADACHE", "FATIGUE", "DIZZINESS", "RASH", "VOMITING",
    "ABDOMINAL PAIN", "DIARRHOEA", "CONSTIPATION", "PRURITUS",
    "BACK PAIN", "MYALGIA", "ARTHRALGIA", "INSOMNIA", "ANXIETY",
    "DYSPNOEA", "COUGH", "HYPERTENSION", "HYPOTENSION", "OEDEMA PERIPHERAL",
    "WEIGHT DECREASED", "WEIGHT INCREASED", "PYREXIA", "ANAEMIA",
    "THROMBOCYTOPENIA", "NEUTROPENIA", "RENAL FAILURE", "URINARY TRACT INFECTION",
    "PNEUMONIA", "DEPRESSION", "SOMNOLENCE", "TREMOR", "CONVULSION",
    "ALOPECIA", "URTICARIA", "PALPITATIONS", "TACHYCARDIA", "BRADYCARDIA",
    "ATRIAL FIBRILLATION", "MYOCARDIAL INFARCTION", "HEPATITIS", "LIVER INJURY",
    "PANCREATITIS", "PULMONARY EMBOLISM", "DEEP VEIN THROMBOSIS",
    "DRUG INEFFECTIVE", "PAIN", "MALAISE",
]

AGE_GROUPS   = [3, 4, 5, 5, 5, 6, 6]    # weighted toward adult + elderly
SEX_CHOICES  = [1, 2, 0]                 # male, female, unknown
DRUG_ROLES   = ["suspect", "concomitant", "interacting"]
YEARS        = list(range(2015, 2024))


# ──────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────

def _base_row(report_id: str, year: int) -> dict:
    return {
        "report_id":           report_id,
        "receive_date":        pd.Timestamp(f"{year}-{rng.integers(1,13):02d}-{rng.integers(1,28):02d}"),
        "year":                year,
        "serious":             int(rng.choice([1, 2], p=[0.35, 0.65])),
        "serious_death":       0,
        "serious_hosp":        0,
        "serious_life_threat": 0,
        "serious_disability":  0,
        "serious_other":       0,
        "patient_sex":         int(rng.choice(SEX_CHOICES, p=[0.45, 0.45, 0.10])),
        "patient_age_group":   int(rng.choice(AGE_GROUPS)),
        "patient_age":         float(rng.integers(18, 85)),
        "drug_role":           rng.choice(DRUG_ROLES),
        "reaction_outcome":    int(rng.integers(1, 7)),
    }


def _finish(row: dict) -> dict:
    """Set is_serious and fill one serious sub-type for serious reports."""
    is_s = (row["serious"] == 1)
    row["is_serious"] = int(is_s)
    if is_s:
        sub = rng.choice(
            ["serious_death", "serious_hosp", "serious_life_threat",
             "serious_disability", "serious_other"],
            p=[0.08, 0.50, 0.15, 0.07, 0.20],
        )
        row[sub] = 1
    return row


def _build_rows(
    drug_name:   str,
    n_reports:   int,
    boost_rxn:   str | None = None,
    boost_prob:  float      = 0.0,
    id_prefix:   str        = "R",
) -> list[dict]:
    """
    Generate *n_reports* flattened (drug × reaction) rows.

    If *boost_rxn* is given, that reaction is injected at *boost_prob*
    extra probability to simulate a detectable signal.
    """
    rows = []
    for i in range(n_reports):
        report_id = f"{id_prefix}{i:07d}"
        year      = int(rng.choice(YEARS))
        base      = _base_row(report_id, year)
        base["drug_name_raw"]  = drug_name
        base["drug_name"]      = drug_name
        base["drug_name_norm"] = drug_name

        # Number of reactions per report: 1–4
        n_rxn = int(rng.choice([1, 2, 3, 4], p=[0.55, 0.30, 0.10, 0.05]))

        for _ in range(n_rxn):
            row     = base.copy()
            # Inject boosted reaction with elevated probability
            if boost_rxn and rng.random() < boost_prob:
                rxn = boost_rxn
            else:
                rxn = rng.choice(COMMON_REACTIONS)

            row["reaction"] = rxn
            rows.append(_finish(row))

    return rows


def _build_background(n_reports: int = 50_000) -> list[dict]:
    rows = []
    for i in range(n_reports):
        report_id = f"BG{i:08d}"
        year      = int(rng.choice(YEARS))
        base      = _base_row(report_id, year)
        drug      = rng.choice(BACKGROUND_DRUGS)
        base["drug_name_raw"]  = drug
        base["drug_name"]      = drug
        base["drug_name_norm"] = drug

        n_rxn = int(rng.choice([1, 2, 3], p=[0.60, 0.30, 0.10]))
        for _ in range(n_rxn):
            row = base.copy()
            row["reaction"] = rng.choice(COMMON_REACTIONS)
            rows.append(_finish(row))

    return rows


# ──────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────

def main() -> None:
    out = Path("data/processed")
    out.mkdir(parents=True, exist_ok=True)

    print("Generating synthetic data…")

    # ── Drug A — cardiac signal ───────────────────────────────
    print("  Drug A (cardiac signal)…")
    rows_a = _build_rows(
        drug_name   = "DEMO DRUG A",
        n_reports   = 5_000,
        boost_rxn   = "MYOCARDIAL INFARCTION",
        boost_prob  = 0.18,      # ~18 % of reports will include this reaction
        id_prefix   = "A",
    )
    df_a = pd.DataFrame(rows_a)
    df_a = add_soc_column(df_a, reaction_col="reaction")
    df_a.to_parquet(out / "demo_drug_a_reports.parquet", index=False)
    print(f"    → {len(df_a):,} rows saved")

    # ── Drug B — hepatic signal ───────────────────────────────
    print("  Drug B (hepatic signal)…")
    rows_b = _build_rows(
        drug_name   = "DEMO DRUG B",
        n_reports   = 4_000,
        boost_rxn   = "HEPATITIS",
        boost_prob  = 0.22,
        id_prefix   = "B",
    )
    df_b = pd.DataFrame(rows_b)
    df_b = add_soc_column(df_b, reaction_col="reaction")
    df_b.to_parquet(out / "demo_drug_b_reports.parquet", index=False)
    print(f"    → {len(df_b):,} rows saved")

    # ── Background corpus ─────────────────────────────────────
    print("  Background corpus (50 000 reports)…")
    bg_rows = _build_background(50_000)
    df_bg   = pd.DataFrame(bg_rows)
    df_bg   = add_soc_column(df_bg, reaction_col="reaction")
    df_bg.to_parquet(out / "background_corpus.parquet", index=False)
    print(f"    → {len(df_bg):,} rows saved")

    print("\nDone! You can now run:")
    print('  python main.py --drug "demo drug a" --steps eda signals train --no-rxnorm')
    print('  python main.py --drug "demo drug b" --steps eda signals --no-rxnorm')


if __name__ == "__main__":
    main()
