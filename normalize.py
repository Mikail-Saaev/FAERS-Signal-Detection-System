"""
src/etl/normalize.py
────────────────────
Normalise raw drug names from FAERS using the free RxNorm REST API
(https://rxnav.nlm.nih.gov/REST).

Strategy (in order of preference)
───────────────────────────────────
1. Exact lookup  – GET /rxcui.json?name=<drug>&search=0
2. Approximate   – GET /approximateTerm.json?term=<drug>&maxEntries=1
3. Pass-through  – return the uppercased raw name if both APIs fail

Results are cached in a local JSON file to avoid redundant calls.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

logger = logging.getLogger(__name__)

_RXNORM_BASE = "https://rxnav.nlm.nih.gov/REST"
_CACHE_FILE  = Path("data/rxnorm_cache.json")
_SLEEP       = 0.15   # seconds between RxNorm calls


# ──────────────────────────────────────────────────────────────────
# Cache helpers
# ──────────────────────────────────────────────────────────────────

def _load_cache(path: Path) -> dict[str, str]:
    if path.exists():
        try:
            return json.loads(path.read_text())
        except Exception:
            pass
    return {}


def _save_cache(cache: dict[str, str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, indent=2))


# ──────────────────────────────────────────────────────────────────
# RxNorm API calls
# ──────────────────────────────────────────────────────────────────

def _rxnorm_exact(name: str) -> Optional[str]:
    """Return normalised name via exact RxNorm lookup, or None."""
    url = f"{_RXNORM_BASE}/rxcui.json"
    try:
        r = requests.get(url, params={"name": name, "search": "0"}, timeout=10)
        if r.status_code != 200:
            return None
        data = r.json()
        rxcui = (
            data.get("idGroup", {})
                .get("rxnormId", [None])[0]
        )
        if not rxcui:
            return None
        # Resolve RxCUI → display name
        name_url = f"{_RXNORM_BASE}/rxcui/{rxcui}/property.json"
        r2 = requests.get(name_url, params={"propName": "RxNorm Name"}, timeout=10)
        if r2.status_code == 200:
            props = r2.json().get("propConceptGroup", {}).get("propConcept", [])
            if props:
                return props[0].get("propValue", "").upper()
    except Exception as exc:
        logger.debug("RxNorm exact lookup error for '%s': %s", name, exc)
    return None


def _rxnorm_approx(name: str) -> Optional[str]:
    """Return best approximate match from RxNorm, or None."""
    url = f"{_RXNORM_BASE}/approximateTerm.json"
    try:
        r = requests.get(url, params={"term": name, "maxEntries": "1"}, timeout=10)
        if r.status_code != 200:
            return None
        candidates = (
            r.json()
             .get("approximateGroup", {})
             .get("candidate", [])
        )
        if candidates:
            return candidates[0].get("name", "").upper()
    except Exception as exc:
        logger.debug("RxNorm approx lookup error for '%s': %s", name, exc)
    return None


# ──────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────

def normalize_drug_name(
    raw_name:   str,
    cache:      dict[str, str],
    use_api:    bool = True,
) -> str:
    """
    Return a normalised drug name for *raw_name*.

    Side-effects: updates *cache* in-place (caller should persist it).
    """
    key = raw_name.upper().strip()
    if not key or key in ("UNKNOWN", ""):
        return "UNKNOWN"

    if key in cache:
        return cache[key]

    normalised = key  # default: pass-through

    if use_api:
        result = _rxnorm_exact(key)
        time.sleep(_SLEEP)
        if not result:
            result = _rxnorm_approx(key)
            time.sleep(_SLEEP)
        if result:
            normalised = result.upper().strip()

    cache[key] = normalised
    return normalised


def normalize_dataframe(
    df:         pd.DataFrame,
    col:        str = "drug_name",
    cache_path: Path = _CACHE_FILE,
    use_api:    bool = True,
    batch_size: int  = 200,
) -> pd.DataFrame:
    """
    Add a ``drug_name_norm`` column to *df* by normalising *col*.

    Parameters
    ----------
    df : pd.DataFrame
    col : str
        Column containing raw drug names.
    cache_path : Path
        Where to persist the RxNorm lookup cache.
    use_api : bool
        If False, only uses the cache (useful for offline / CI runs).
    batch_size : int
        How many unique names to resolve before saving the cache.

    Returns
    -------
    pd.DataFrame  (copy with ``drug_name_norm`` column added)
    """
    df = df.copy()
    cache = _load_cache(cache_path)
    unique_names = df[col].dropna().unique().tolist()

    logger.info("Normalising %d unique drug names (cache has %d entries)…",
                len(unique_names), len(cache))

    for i, name in enumerate(unique_names):
        normalize_drug_name(str(name), cache, use_api=use_api)
        if (i + 1) % batch_size == 0:
            _save_cache(cache, cache_path)
            logger.info("  … %d/%d normalised", i + 1, len(unique_names))

    _save_cache(cache, cache_path)
    logger.info("RxNorm cache saved to %s", cache_path)

    df["drug_name_norm"] = df[col].map(
        lambda v: cache.get(str(v).upper().strip(), str(v).upper().strip())
    )
    return df
