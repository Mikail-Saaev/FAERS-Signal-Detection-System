"""
src/etl/download.py
───────────────────
Downloads adverse-event reports from the openFDA FAERS API.

Key points
──────────
- openFDA returns at most 1 000 results per call and blocks skip > 25 000.
- We work around that cap by splitting queries into per-year windows.
- Each raw report (one patient episode) is flattened into one row per
  (drug × reaction) pair so the DataFrame is easy to aggregate later.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Optional

import pandas as pd
import requests
from tqdm import tqdm

logger = logging.getLogger(__name__)

_OPENFDA_URL = "https://api.fda.gov/drug/event.json"
_MAX_LIMIT   = 1_000
_MAX_SKIP    = 25_000


# ──────────────────────────────────────────────────────────────────
# Public helpers
# ──────────────────────────────────────────────────────────────────

def fetch_drug_reports(
    drug_name:  str,
    total_limit: int = 10_000,
    api_key:    Optional[str] = None,
    start_year: int = 2015,
    end_year:   int = 2023,
    sleep:      float = 0.35,
) -> pd.DataFrame:
    """
    Fetch FAERS adverse-event reports for *drug_name*.

    Parameters
    ----------
    drug_name : str
        Generic or brand name to search (case-insensitive, spaces OK).
    total_limit : int
        Maximum rows to return (one row = one drug × reaction pair).
    api_key : str, optional
        openFDA API key (raises rate limit from 40 to 240 req/min).
    start_year, end_year : int
        Calendar year window to query.
    sleep : float
        Seconds to pause between HTTP calls to respect rate limits.

    Returns
    -------
    pd.DataFrame
    """
    rows: list[dict] = []
    years  = list(range(start_year, end_year + 1))
    budget = max(1, total_limit // len(years))  # rows per year

    for year in tqdm(years, desc=f"Downloading '{drug_name}'", unit="yr"):
        if len(rows) >= total_limit:
            break
        year_rows = _fetch_year(drug_name, year, budget, api_key, sleep)
        rows.extend(year_rows)
        logger.info("  %d  → %d rows this year (total %d)", year, len(year_rows), len(rows))

    df = pd.DataFrame(rows[:total_limit])
    logger.info("fetch_drug_reports: %d rows for '%s'", len(df), drug_name)
    return df


def fetch_background_corpus(
    total_limit: int = 50_000,
    api_key:    Optional[str] = None,
    start_year: int = 2020,
    end_year:   int = 2023,
    sleep:      float = 0.35,
) -> pd.DataFrame:
    """
    Fetch a random background sample of *all* FAERS reports (no drug filter).
    Used as the denominator pool for PRR / ROR calculations.
    """
    rows: list[dict] = []
    years  = list(range(start_year, end_year + 1))
    budget = max(1, total_limit // len(years))

    for year in tqdm(years, desc="Background corpus", unit="yr"):
        if len(rows) >= total_limit:
            break
        year_rows = _fetch_year(None, year, budget, api_key, sleep)
        rows.extend(year_rows)
        logger.info("  background %d → %d rows (total %d)", year, len(year_rows), len(rows))

    df = pd.DataFrame(rows[:total_limit])
    logger.info("fetch_background_corpus: %d rows", len(df))
    return df


# ──────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────

def _fetch_year(
    drug_name: Optional[str],
    year:      int,
    limit:     int,
    api_key:   Optional[str],
    sleep:     float,
) -> list[dict]:
    """Paginate through one year's worth of reports."""
    date_lo = f"{year}0101"
    date_hi = f"{year}1231"

    if drug_name:
        # Try the openFDA-normalised generic name first; fall back to raw product name
        search = (
            f'(patient.drug.openfda.generic_name:"{drug_name}"'
            f' OR patient.drug.medicinalproduct:"{drug_name}")'
            f' AND receivedate:[{date_lo} TO {date_hi}]'
        )
    else:
        search = f"receivedate:[{date_lo} TO {date_hi}]"

    rows: list[dict] = []
    skip = 0

    while skip < min(_MAX_SKIP, limit * 10):
        batch = min(_MAX_LIMIT, max(1, limit - len(rows)))
        params: dict = {"search": search, "limit": batch, "skip": skip}
        if api_key:
            params["api_key"] = api_key

        try:
            resp = requests.get(_OPENFDA_URL, params=params, timeout=30)

            if resp.status_code == 404:
                break  # No data for this query window

            if resp.status_code == 429:
                logger.warning("Rate-limited — sleeping 60 s")
                time.sleep(60)
                continue

            resp.raise_for_status()
            data    = resp.json()
            results = data.get("results", [])

            if not results:
                break

            for report in results:
                rows.extend(_parse_report(report))

            total_avail = data.get("meta", {}).get("results", {}).get("total", 0)
            skip       += len(results)

            if skip >= total_avail or skip >= _MAX_SKIP or len(rows) >= limit:
                break

            time.sleep(sleep)

        except requests.RequestException as exc:
            logger.error("HTTP error (year=%d, skip=%d): %s", year, skip, exc)
            time.sleep(5)
            break

    return rows


def _parse_report(report: dict) -> list[dict]:
    """
    Flatten one openFDA report into N rows
    where N = len(drugs) × len(reactions).
    """
    rows: list[dict] = []

    base = {
        "report_id":              report.get("safetyreportid", ""),
        "receive_date":           _parse_date(report.get("receivedate", "")),
        "serious":                _int(report.get("serious")),
        "serious_death":          _int(report.get("seriousnessdeath")),
        "serious_hosp":           _int(report.get("seriousnesshospitalization")),
        "serious_life_threat":    _int(report.get("seriousnesslifethreatening")),
        "serious_disability":     _int(report.get("seriousnessdisabling")),
        "serious_other":          _int(report.get("seriousnessother")),
    }

    patient = report.get("patient", {})
    base["patient_sex"]       = _int(patient.get("patientsex"))
    base["patient_age_group"] = _int(patient.get("patientagegroup"))
    base["patient_age"]       = _float(patient.get("patientonsetage"))

    drugs     = patient.get("drug", [])
    reactions = patient.get("reaction", [])

    if not drugs or not reactions:
        return rows

    for drug in drugs:
        drug_name, drug_role = _extract_drug_info(drug)
        for rxn in reactions:
            row = base.copy()
            row["drug_name_raw"]   = drug_name
            row["drug_name"]       = drug_name.upper().strip()
            row["drug_role"]       = drug_role
            row["reaction"]        = rxn.get("reactionmeddrapt", "").upper().strip()
            row["reaction_outcome"] = _int(rxn.get("reactionoutcome"))
            rows.append(row)

    return rows


def _extract_drug_info(drug: dict) -> tuple[str, str]:
    openfda   = drug.get("openfda", {})
    generic   = openfda.get("generic_name",  [])
    brand     = openfda.get("brand_name",    [])
    raw       = drug.get("medicinalproduct", "UNKNOWN")

    name      = (generic or brand or [raw])[0]
    role_code = _int(drug.get("drugcharacterization"))
    role      = {1: "suspect", 2: "concomitant", 3: "interacting"}.get(role_code, "unknown")
    return name, role


def _parse_date(s: str) -> Optional[datetime]:
    if not s or len(s) < 8:
        return None
    try:
        return datetime.strptime(s[:8], "%Y%m%d")
    except ValueError:
        return None


def _int(v) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def _float(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0
