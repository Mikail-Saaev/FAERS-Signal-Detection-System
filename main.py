#!/usr/bin/env python3
"""
FAERS Signal Detection — Command-Line Interface
================================================

Usage examples
──────────────
# Full pipeline (download → EDA → signals → train)
python main.py --drug aspirin --steps all

# Only ETL + EDA
python main.py --drug metformin --steps etl eda --limit 5000

# Signal detection on already-downloaded data
python main.py --drug aspirin --steps signals

# Train severity model only
python main.py --drug aspirin --steps train

# Force re-download (ignore cached data)
python main.py --drug atorvastatin --steps etl eda --limit 10000 --force

Options
───────
--drug          Drug name to analyse (required for etl / signals)
--steps         Space-separated list: etl | eda | signals | train | all
--limit         Max FAERS rows to download (default: 10 000)
--bg-limit      Max background corpus rows (default: 50 000)
--start-year    Start year for download window (default: 2015)
--end-year      End year for download window (default: 2023)
--api-key       openFDA API key (optional, raises rate limit)
--no-rxnorm     Skip RxNorm normalisation (faster, offline mode)
--force         Force re-download even if cached data exists
--config        Path to config.yaml (default: config.yaml)
--log-level     Logging verbosity: DEBUG | INFO | WARNING (default: INFO)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml


# ──────────────────────────────────────────────────────────────────
# Logging setup
# ──────────────────────────────────────────────────────────────────

def _setup_logging(level: str) -> None:
    fmt = "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s"
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO),
                        format=fmt, datefmt="%H:%M:%S")


# ──────────────────────────────────────────────────────────────────
# Step runners
# ──────────────────────────────────────────────────────────────────

def run_etl(args: argparse.Namespace, cfg: dict) -> None:
    from src.etl.pipeline import run_etl as _run_etl
    log = logging.getLogger("etl")

    if not args.drug:
        log.error("--drug is required for the ETL step.")
        sys.exit(1)

    log.info("Starting ETL for drug: '%s'", args.drug)
    drug_df, bg_df = _run_etl(
        drug_name    = args.drug,
        total_limit  = args.limit,
        bg_limit     = args.bg_limit,
        api_key      = args.api_key,
        start_year   = args.start_year,
        end_year     = args.end_year,
        use_rxnorm   = not args.no_rxnorm,
        config_path  = args.config,
        force_reload = args.force,
    )
    log.info("ETL complete — drug: %d rows | background: %d rows",
             len(drug_df), len(bg_df))


def run_eda(args: argparse.Namespace, cfg: dict) -> None:
    from src.eda.visualize import run_eda as _run_eda
    from src.etl.pipeline  import load_config

    log = logging.getLogger("eda")

    if not args.drug:
        log.error("--drug is required for the EDA step.")
        sys.exit(1)

    proc_dir  = Path(cfg["paths"]["processed"])
    slug      = args.drug.lower().replace(" ", "_")
    parquet   = proc_dir / f"{slug}_reports.parquet"

    if not parquet.exists():
        log.error("Processed data not found at %s. Run --steps etl first.", parquet)
        sys.exit(1)

    import pandas as pd
    df = pd.read_parquet(parquet)
    log.info("Loaded %d rows from %s", len(df), parquet)

    _run_eda(
        df           = df,
        drug_name    = args.drug,
        figures_dir  = cfg["paths"]["figures"],
    )


def run_signals(args: argparse.Namespace, cfg: dict) -> None:
    from src.signals.disproportionality import (
        compute_signals, print_signal_table, save_signal_report,
    )

    log = logging.getLogger("signals")

    if not args.drug:
        log.error("--drug is required for the signals step.")
        sys.exit(1)

    import pandas as pd

    proc_dir = Path(cfg["paths"]["processed"])
    slug     = args.drug.lower().replace(" ", "_")
    drug_f   = proc_dir / f"{slug}_reports.parquet"
    bg_f     = proc_dir / "background_corpus.parquet"

    if not drug_f.exists():
        log.error("Drug data not found at %s. Run --steps etl first.", drug_f)
        sys.exit(1)

    drug_df = pd.read_parquet(drug_f)
    bg_df   = pd.read_parquet(bg_f) if bg_f.exists() else pd.DataFrame()

    if bg_df.empty:
        log.warning(
            "No background corpus found at %s. "
            "Signal metrics will be computed against drug data only "
            "(less accurate). Run --steps etl to download background corpus.",
            bg_f,
        )
        bg_df = drug_df  # fallback

    s_cfg = cfg["signals"]
    signals_df = compute_signals(
        drug_df    = drug_df,
        bg_df      = bg_df,
        drug_name  = args.drug,
        min_cases  = s_cfg["min_cases"],
        prr_thresh = s_cfg["prr_threshold"],
        chi2_thresh= s_cfg["chi2_threshold"],
    )

    print_signal_table(signals_df)

    if not signals_df.empty:
        out_path = (
            Path(cfg["paths"]["processed"]) /
            f"{slug}_signals.xlsx"
        )
        save_signal_report(signals_df, str(out_path), args.drug)
        log.info("Signal report → %s", out_path)


def run_train(args: argparse.Namespace, cfg: dict) -> None:
    from src.models.train import train_and_evaluate

    log = logging.getLogger("train")

    import pandas as pd
    from pathlib import Path

    proc_dir = Path(cfg["paths"]["processed"])

    # Try to find any processed parquet (not background)
    parquets = [p for p in proc_dir.glob("*.parquet") if "background" not in p.name]

    if not parquets:
        log.error("No processed data found in %s. Run --steps etl first.", proc_dir)
        sys.exit(1)

    # Use drug-specific file if --drug given, otherwise concat all
    if args.drug:
        slug    = args.drug.lower().replace(" ", "_")
        target  = proc_dir / f"{slug}_reports.parquet"
        if target.exists():
            parquets = [target]

    df = pd.concat([pd.read_parquet(p) for p in parquets], ignore_index=True)
    log.info("Training on %d rows from %d file(s)", len(df), len(parquets))

    m_cfg = cfg["model"]
    results = train_and_evaluate(
        df           = df,
        models_dir   = cfg["paths"]["models"],
        figures_dir  = cfg["paths"]["figures"],
        test_size    = m_cfg["test_size"],
        random_state = m_cfg["random_state"],
        cv_folds     = m_cfg["cv_folds"],
        rf_params    = m_cfg.get("rf"),
        xgb_params   = m_cfg.get("xgb"),
    )

    log.info("Results summary:")
    for model_name, metrics in results.items():
        log.info("  %-20s AUC=%.4f  AP=%.4f  CV-AUC=%.4f±%.4f",
                 model_name, metrics["auc"], metrics["ap"],
                 metrics["cv_auc"], metrics["cv_std"])


# ──────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="FAERS Pharmacovigilance Signal Detection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--drug",       type=str,  default=None,
                   help="Drug name to analyse (e.g. 'aspirin', 'metformin')")
    p.add_argument("--steps",      nargs="+", default=["all"],
                   choices=["etl", "eda", "signals", "train", "all"],
                   help="Pipeline steps to run")
    p.add_argument("--limit",      type=int,  default=10_000,
                   help="Max FAERS rows to download for the drug")
    p.add_argument("--bg-limit",   type=int,  default=50_000,
                   help="Max background corpus rows")
    p.add_argument("--start-year", type=int,  default=2015,
                   help="Start year for FAERS download window")
    p.add_argument("--end-year",   type=int,  default=2023,
                   help="End year for FAERS download window")
    p.add_argument("--api-key",    type=str,  default=None,
                   help="openFDA API key (optional)")
    p.add_argument("--no-rxnorm",  action="store_true",
                   help="Skip RxNorm normalisation (offline mode)")
    p.add_argument("--force",      action="store_true",
                   help="Re-download even if cached data exists")
    p.add_argument("--config",     type=str,  default="config.yaml",
                   help="Path to config.yaml")
    p.add_argument("--log-level",  type=str,  default="INFO",
                   help="Logging level: DEBUG | INFO | WARNING")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    _setup_logging(args.log_level)

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    steps = args.steps
    if "all" in steps:
        steps = ["etl", "eda", "signals", "train"]

    log = logging.getLogger("main")
    log.info("Running steps: %s", steps)

    if "etl" in steps:
        run_etl(args, cfg)

    if "eda" in steps:
        run_eda(args, cfg)

    if "signals" in steps:
        run_signals(args, cfg)

    if "train" in steps:
        run_train(args, cfg)

    log.info("All done.")


if __name__ == "__main__":
    main()
