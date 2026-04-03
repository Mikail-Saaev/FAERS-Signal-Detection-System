"""
src/models/features.py
───────────────────────
Feature engineering pipeline for the severity prediction model.

Target variable
───────────────
``is_serious`` (binary, 1 = serious report, 0 = non-serious)

Feature groups
──────────────
1. Patient demographics  : sex, age group
2. Drug characteristics  : normalised name (label-encoded), drug role
3. Reaction profile      : SOC category (label-encoded)
4. Temporal              : year, quarter
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

_ENCODERS_FILE = "models_output/label_encoders.pkl"

# Cardinality cap: rare categories are bucketed as "__OTHER__"
_RARE_THRESHOLD = 10


# ──────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────

def _cap_rare(series: pd.Series, threshold: int = _RARE_THRESHOLD) -> pd.Series:
    """Replace values that appear fewer than *threshold* times with '__OTHER__'."""
    counts = series.value_counts()
    rare   = counts[counts < threshold].index
    return series.replace(rare, "__OTHER__")


# ──────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────

FEATURE_COLS = [
    "patient_sex",
    "patient_age_group",
    "drug_role_enc",
    "drug_name_enc",
    "reaction_soc_enc",
    "year",
]

TARGET_COL = "is_serious"


def build_features(
    df:              pd.DataFrame,
    fit_encoders:    bool              = True,
    encoder_path:    str               = _ENCODERS_FILE,
    rare_threshold:  int               = _RARE_THRESHOLD,
) -> tuple[pd.DataFrame, pd.Series, Optional[dict]]:
    """
    Transform raw FAERS DataFrame into (X, y, encoders).

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame from the ETL pipeline.
    fit_encoders : bool
        If True, fit new LabelEncoders and save them.
        If False, load saved encoders (for inference / test sets).
    encoder_path : str
        Where to save / load the encoder dict.

    Returns
    -------
    X : pd.DataFrame   shape (n_samples, n_features)
    y : pd.Series      shape (n_samples,)
    encoders : dict    {column_name: LabelEncoder}
    """
    df = df.copy()

    # ── 1. Target ──────────────────────────────────────────────
    if TARGET_COL not in df.columns:
        raise ValueError(f"Target column '{TARGET_COL}' missing from DataFrame.")
    y = df[TARGET_COL].astype(int)

    # ── 2. Temporal features ───────────────────────────────────
    if "year" not in df.columns:
        df["year"] = pd.to_datetime(df.get("receive_date"), errors="coerce").dt.year
    df["year"] = df["year"].fillna(df["year"].median()).astype(int)

    # ── 3. Numeric demographics ────────────────────────────────
    df["patient_sex"]       = df["patient_sex"].fillna(0).astype(int)
    df["patient_age_group"] = df["patient_age_group"].fillna(0).astype(int)

    # ── 4. Categorical encoding ────────────────────────────────
    cat_mappings = {
        "drug_role":     ("drug_role_enc",      "drug_role"),
        "drug_name_norm": ("drug_name_enc",     "drug_name_norm"),
        "reaction_soc":  ("reaction_soc_enc",   "reaction_soc"),
    }

    # Fallback if drug_name_norm is missing
    for src_col in list(cat_mappings.keys()):
        if src_col not in df.columns:
            alt = src_col.replace("_norm", "")
            if alt in df.columns:
                df[src_col] = df[alt]
            else:
                df[src_col] = "UNKNOWN"

    if fit_encoders:
        encoders: dict[str, LabelEncoder] = {}
        for src_col, (enc_col, _) in cat_mappings.items():
            df[src_col] = _cap_rare(df[src_col].fillna("UNKNOWN").astype(str), rare_threshold)
            le           = LabelEncoder()
            df[enc_col]  = le.fit_transform(df[src_col])
            encoders[enc_col] = le
        _save_encoders(encoders, encoder_path)
    else:
        encoders = _load_encoders(encoder_path)
        for src_col, (enc_col, _) in cat_mappings.items():
            df[src_col]  = _cap_rare(df[src_col].fillna("UNKNOWN").astype(str), rare_threshold)
            le           = encoders.get(enc_col)
            if le is None:
                logger.warning("No encoder for '%s' — filling with 0.", enc_col)
                df[enc_col] = 0
            else:
                # Handle unseen labels
                known   = set(le.classes_)
                df[src_col] = df[src_col].apply(
                    lambda v: v if v in known else le.classes_[0]
                )
                df[enc_col] = le.transform(df[src_col])

    # ── 5. Final feature matrix ────────────────────────────────
    available = [c for c in FEATURE_COLS if c in df.columns]
    missing   = [c for c in FEATURE_COLS if c not in df.columns]
    if missing:
        logger.warning("Missing feature columns (will use 0): %s", missing)
        for c in missing:
            df[c] = 0

    X = df[FEATURE_COLS].copy()

    logger.info(
        "build_features: X shape=%s, y shape=%s, positive rate=%.2f%%",
        X.shape, y.shape, 100 * y.mean(),
    )
    return X, y, encoders


def _save_encoders(encoders: dict, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(encoders, fh)
    logger.info("Label encoders saved → %s", path)


def _load_encoders(path: str) -> dict:
    with open(path, "rb") as fh:
        return pickle.load(fh)
