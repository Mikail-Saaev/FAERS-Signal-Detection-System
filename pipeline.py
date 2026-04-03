"""
src/etl/pipeline.py
────────────────────
Full ETL pipeline:
  1. Download drug reports + background corpus from openFDA
  2. Normalise drug names via RxNorm
  3. Map MedDRA PT reactions to System Organ Class (SOC)
  4. Persist processed DataFrames to disk
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml

from src.etl.download   import fetch_drug_reports, fetch_background_corpus
from src.etl.normalize  import normalize_dataframe
from src.meddra.mapping import add_soc_column

logger = logging.getLogger(__name__)


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def run_etl(
    drug_name:    str,
    total_limit:  int  = 10_000,
    bg_limit:     int  = 50_000,
    api_key:      Optional[str]  = None,
    start_year:   int  = 2015,
    end_year:     int  = 2023,
    use_rxnorm:   bool = True,
    config_path:  str  = "config.yaml",
    force_reload: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run the complete ETL pipeline for *drug_name*.

    Returns
    -------
    drug_df : pd.DataFrame
        Reports filtered to the drug of interest.
    bg_df : pd.DataFrame
        Background corpus (all drugs, used for denominator).
    """
    cfg       = load_config(config_path)
    raw_dir   = Path(cfg["paths"]["raw_data"])
    proc_dir  = Path(cfg["paths"]["processed"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    drug_slug  = drug_name.lower().replace(" ", "_")
    drug_proc  = proc_dir / f"{drug_slug}_reports.parquet"
    bg_proc    = proc_dir / "background_corpus.parquet"

    # ── Drug reports ─────────────────────────────────────────────
    if not force_reload and drug_proc.exists():
        logger.info("Loading cached drug reports from %s", drug_proc)
        drug_df = pd.read_parquet(drug_proc)
    else:
        logger.info("=== ETL Step 1/3 : Download drug reports ===")
        drug_df = fetch_drug_reports(
            drug_name   = drug_name,
            total_limit = total_limit,
            api_key     = api_key,
            start_year  = start_year,
            end_year    = end_year,
        )
        if drug_df.empty:
            logger.warning("No reports found for '%s'.", drug_name)
            return drug_df, pd.DataFrame()

        logger.info("=== ETL Step 2/3 : Normalise drug names ===")
        drug_df = normalize_dataframe(drug_df, use_api=use_rxnorm)

        logger.info("=== ETL Step 3/3 : Map MedDRA SOC ===")
        drug_df = add_soc_column(drug_df, reaction_col="reaction")
        drug_df = _clean(drug_df)
        drug_df.to_parquet(drug_proc, index=False)
        logger.info("Drug reports saved → %s  (%d rows)", drug_proc, len(drug_df))

    # ── Background corpus ─────────────────────────────────────────
    if not force_reload and bg_proc.exists():
        logger.info("Loading cached background corpus from %s", bg_proc)
        bg_df = pd.read_parquet(bg_proc)
    else:
        logger.info("=== Downloading background corpus ===")
        bg_df = fetch_background_corpus(
            total_limit = bg_limit,
            api_key     = api_key,
            start_year  = max(start_year, end_year - 3),
            end_year    = end_year,
        )
        if not bg_df.empty:
            bg_df = normalize_dataframe(bg_df, use_api=use_rxnorm)
            bg_df = add_soc_column(bg_df, reaction_col="reaction")
            bg_df = _clean(bg_df)
            bg_df.to_parquet(bg_proc, index=False)
            logger.info("Background corpus saved → %s  (%d rows)", bg_proc, len(bg_df))

    logger.info(
        "ETL complete — drug: %d rows | background: %d rows",
        len(drug_df), len(bg_df),
    )
    return drug_df, bg_df


# ──────────────────────────────────────────────────────────────────
# Shared cleaning steps
# ──────────────────────────────────────────────────────────────────

def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Light cleaning applied to all DataFrames before saving."""
    df = df.copy()

    # Drop rows without a drug name or reaction
    df = df[df["drug_name"].notna() & (df["drug_name"] != "")]
    df = df[df["reaction"].notna()   & (df["reaction"]   != "")]

    # Normalise sex encoding (0 → NaN, keep 1=male / 2=female)
    df["patient_sex"] = df["patient_sex"].replace(0, pd.NA)

    # Parse receive_date if it arrived as string
    if df["receive_date"].dtype == object:
        df["receive_date"] = pd.to_datetime(df["receive_date"], errors="coerce")

    df["year"] = pd.to_datetime(df["receive_date"], errors="coerce").dt.year

    # Binary severity flag (1 = serious)
    df["is_serious"] = (df["serious"] == 1).astype(int)

    return df.reset_index(drop=True)
