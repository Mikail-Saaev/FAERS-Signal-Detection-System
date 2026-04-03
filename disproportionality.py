"""
src/signals/disproportionality.py
───────────────────────────────────
Pharmacovigilance signal-detection metrics.

Implements three standard methods used by regulators:

┌─────────┬───────────────────────────────────────────────────────┐
│ Method  │ Description                                           │
├─────────┼───────────────────────────────────────────────────────┤
│ PRR     │ Proportional Reporting Ratio (Evans et al. 2001)      │
│ ROR     │ Reporting Odds Ratio  (van Puijenbroek et al. 2002)   │
│ IC      │ Information Component (Bayesian, WHO Uppsala)         │
└─────────┴───────────────────────────────────────────────────────┘

Signal rule (EMA recommendation, one of the following must hold):
  • PRR ≥ 2  AND  chi² ≥ 3.84  AND  n_de ≥ 3
  • ROR lower 95 % CI > 1

References
──────────
  Evans SJW et al. (2001). Use of proportional reporting ratios.
    Drug Saf, 23(6):483-487.
  van Puijenbroek EP et al. (2002). Reporting odds ratio.
    Drug Saf, 25(6):453-458.
  Bate A et al. (1998). Bayesian confidence propagation neural network.
    Eur J Clin Pharmacol, 54(4):315-319.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import scipy.stats as stats

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────
# Data structures
# ──────────────────────────────────────────────────────────────────

@dataclass
class ContingencyTable:
    """
    Standard 2×2 table for one (drug, event) pair.

             | Event | No event |   Total
    ---------+-------+----------+---------
    Drug     |   a   |    b     |  a + b
    No drug  |   c   |    d     |  c + d
    ---------+-------+----------+---------
    Total    | a + c |  b + d   |    N
    """
    a: int   # drug AND event
    b: int   # drug AND NOT event
    c: int   # NOT drug AND event
    d: int   # NOT drug AND NOT event

    @property
    def n(self) -> int:
        return self.a + self.b + self.c + self.d

    @property
    def n_drug(self) -> int:
        return self.a + self.b

    @property
    def n_event(self) -> int:
        return self.a + self.c


@dataclass
class SignalResult:
    drug:      str
    event:     str
    n_de:      int          # co-occurrence count  (= a)
    prr:       float
    prr_ci_lo: float
    prr_ci_hi: float
    chi2:      float
    ror:       float
    ror_ci_lo: float
    ror_ci_hi: float
    ic:        float
    ic_ci_lo:  float        # IC – 2SD (lower bound)
    is_signal: bool
    signal_methods: list[str] = field(default_factory=list)


# ──────────────────────────────────────────────────────────────────
# Core calculations (single drug-event pair)
# ──────────────────────────────────────────────────────────────────

def _prr(t: ContingencyTable, ci: float = 0.95) -> tuple[float, float, float, float]:
    """Return (PRR, lower_CI, upper_CI, chi2)."""
    if t.a == 0 or t.n_drug == 0 or (t.n_event - t.a) == 0 or (t.n - t.n_drug) == 0:
        return np.nan, np.nan, np.nan, np.nan

    p_drug    = t.a / t.n_drug
    p_no_drug = (t.n_event - t.a) / (t.n - t.n_drug)

    if p_no_drug == 0:
        return np.nan, np.nan, np.nan, np.nan

    prr_val = p_drug / p_no_drug

    # SE of ln(PRR)
    se = np.sqrt(
        (t.b / (t.a * t.n_drug)) +
        (t.d / ((t.n_event - t.a) * (t.n - t.n_drug)))
    )

    z    = stats.norm.ppf(1 - (1 - ci) / 2)
    lo   = np.exp(np.log(prr_val) - z * se)
    hi   = np.exp(np.log(prr_val) + z * se)

    # Chi-squared (Pearson)
    expected = t.n_drug * t.n_event / t.n
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chi2 = ((t.a - expected) ** 2) / expected if expected > 0 else np.nan

    return prr_val, lo, hi, chi2


def _ror(t: ContingencyTable, ci: float = 0.95) -> tuple[float, float, float]:
    """Return (ROR, lower_CI, upper_CI)."""
    a, b, c, d = t.a, t.b, t.c, t.d
    if a == 0 or b == 0 or c == 0 or d == 0:
        return np.nan, np.nan, np.nan

    ror_val = (a * d) / (b * c)
    se      = np.sqrt(1/a + 1/b + 1/c + 1/d)
    z       = stats.norm.ppf(1 - (1 - ci) / 2)
    lo      = np.exp(np.log(ror_val) - z * se)
    hi      = np.exp(np.log(ror_val) + z * se)
    return ror_val, lo, hi


def _ic(t: ContingencyTable) -> tuple[float, float]:
    """
    Information Component (Bayesian).
    IC = log2(E[lambda]) where lambda ~ Gamma posterior.
    Lower bound = IC – 2*SD  (Bate 1998 approximation).
    """
    a, n, n_drug, n_event = t.a, t.n, t.n_drug, t.n_event
    if n == 0 or n_drug == 0 or n_event == 0:
        return np.nan, np.nan

    expected  = n_drug * n_event / n
    alpha     = a + 0.5
    beta_par  = n - a + 0.5

    # E[lambda] = (a + 0.5) / (expected + 0.5)  ← Bayesian shrinkage
    ic_val    = np.log2((a + 0.5) / (expected + 0.5))

    # Variance approximation (Norén 2006)
    var_ic    = (1 / ((a + 0.5) * np.log(2)**2)) * (
        (a + 0.5) / (expected + 0.5) * (1 - (a + 0.5) / (alpha + beta_par))
    )
    ic_lo     = ic_val - 2 * np.sqrt(max(var_ic, 0))
    return ic_val, ic_lo


# ──────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────

def compute_signals(
    drug_df:    pd.DataFrame,
    bg_df:      pd.DataFrame,
    drug_name:  str,
    drug_col:   str   = "drug_name_norm",
    event_col:  str   = "reaction",
    min_cases:  int   = 3,
    prr_thresh: float = 2.0,
    ror_thresh: float = 1.0,    # lower CI must exceed this
    chi2_thresh:float = 3.84,
    ci:         float = 0.95,
) -> pd.DataFrame:
    """
    Compute PRR, ROR, and IC for every (drug_name, event) pair in *drug_df*
    against the background corpus *bg_df*.

    Parameters
    ----------
    drug_df : pd.DataFrame
        Reports containing the drug of interest.
    bg_df : pd.DataFrame
        Background corpus of all reports.
    drug_name : str
        Normalised drug name to analyse.
    min_cases : int
        Minimum co-occurrences to compute a metric.
    prr_thresh, ror_thresh, chi2_thresh : float
        Thresholds for calling a signal.

    Returns
    -------
    pd.DataFrame
        One row per event, sorted by PRR descending.
        Columns: drug, event, n_de, prr, prr_ci_lo, prr_ci_hi,
                 chi2, ror, ror_ci_lo, ror_ci_hi, ic, ic_ci_lo,
                 is_signal, signal_methods.
    """
    # Normalise inputs
    drug_upper = drug_name.upper().strip()
    drug_col_  = drug_col if drug_col in drug_df.columns else "drug_name"

    # Make sure bg_df contains the drug_df rows
    combined = pd.concat([drug_df, bg_df], ignore_index=True).drop_duplicates("report_id")

    N = combined["report_id"].nunique()
    logger.info("Signal analysis: N=%d unique reports in corpus", N)

    # All unique reports flagged as containing this drug
    drug_reports = set(
        combined.loc[
            combined[drug_col_].str.upper().str.strip() == drug_upper, "report_id"
        ].dropna()
    )
    n_drug = len(drug_reports)

    if n_drug == 0:
        logger.warning("Drug '%s' not found in combined corpus.", drug_name)
        return pd.DataFrame()

    logger.info("  n_drug = %d reports contain '%s'", n_drug, drug_name)

    # Event counts in drug reports
    drug_event_counts = (
        combined.loc[combined["report_id"].isin(drug_reports)]
                .groupby(event_col)["report_id"]
                .nunique()
    )

    # Event counts in all reports
    all_event_counts = combined.groupby(event_col)["report_id"].nunique()

    results: list[dict] = []

    for event, a in drug_event_counts.items():
        if a < min_cases:
            continue

        n_event = int(all_event_counts.get(event, 0))
        if n_event < min_cases:
            continue

        b = n_drug  - a
        c = n_event - a
        d = N - a - b - c

        if b < 0 or c < 0 or d < 0:
            continue

        t = ContingencyTable(a=a, b=b, c=c, d=d)

        prr_val,  prr_lo,  prr_hi,  chi2_val = _prr(t, ci)
        ror_val,  ror_lo,  ror_hi           = _ror(t, ci)
        ic_val,   ic_lo                    = _ic(t)

        # Signal calling
        methods: list[str] = []
        if (not np.isnan(prr_val)  and prr_val  >= prr_thresh and
            not np.isnan(chi2_val) and chi2_val >= chi2_thresh and
            a >= min_cases):
            methods.append("PRR")

        if not np.isnan(ror_lo) and ror_lo > ror_thresh:
            methods.append("ROR")

        if not np.isnan(ic_lo) and ic_lo > 0:
            methods.append("IC")

        results.append({
            "drug":          drug_name,
            "event":         event,
            "n_de":          int(a),
            "prr":           round(prr_val,  3) if not np.isnan(prr_val)  else None,
            "prr_ci_lo":     round(prr_lo,   3) if not np.isnan(prr_lo)   else None,
            "prr_ci_hi":     round(prr_hi,   3) if not np.isnan(prr_hi)   else None,
            "chi2":          round(chi2_val, 3) if not np.isnan(chi2_val) else None,
            "ror":           round(ror_val,  3) if not np.isnan(ror_val)  else None,
            "ror_ci_lo":     round(ror_lo,   3) if not np.isnan(ror_lo)   else None,
            "ror_ci_hi":     round(ror_hi,   3) if not np.isnan(ror_hi)   else None,
            "ic":            round(ic_val,   3) if not np.isnan(ic_val)   else None,
            "ic_ci_lo":      round(ic_lo,    3) if not np.isnan(ic_lo)    else None,
            "is_signal":     len(methods) > 0,
            "signal_methods": ", ".join(methods) if methods else "",
        })

    if not results:
        logger.warning("No events passed min_cases=%d for drug '%s'.", min_cases, drug_name)
        return pd.DataFrame()

    out = (
        pd.DataFrame(results)
          .sort_values("prr", ascending=False, na_position="last")
          .reset_index(drop=True)
    )

    n_signals = out["is_signal"].sum()
    logger.info(
        "compute_signals: %d events analysed, %d signals detected for '%s'.",
        len(out), n_signals, drug_name,
    )
    return out


def print_signal_table(df: pd.DataFrame, top_n: int = 30) -> None:
    """Pretty-print the top-*n* signals to stdout."""
    if df.empty:
        print("No signals found.")
        return

    signals  = df[df["is_signal"]].head(top_n)
    no_sig   = df[~df["is_signal"]].head(max(0, top_n - len(signals)))
    combined = pd.concat([signals, no_sig])

    display_cols = [
        "event", "n_de", "prr", "prr_ci_lo", "prr_ci_hi",
        "ror", "ror_ci_lo", "ror_ci_hi", "ic", "ic_ci_lo",
        "is_signal", "signal_methods",
    ]
    cols = [c for c in display_cols if c in combined.columns]

    print(f"\n{'='*80}")
    print(f"  SIGNAL TABLE  (drug: {df['drug'].iloc[0]})")
    print(f"  {len(df[df['is_signal']])} signal(s) detected out of {len(df)} events analysed")
    print(f"{'='*80}")
    print(combined[cols].to_string(index=False))
    print(f"{'='*80}\n")


def save_signal_report(
    df:       pd.DataFrame,
    path:     str,
    drug_name:str,
) -> None:
    """Save signal results to an Excel file with colour highlighting."""
    import openpyxl
    from openpyxl.styles import PatternFill, Font, Alignment

    df.to_excel(path, index=False, engine="openpyxl")

    wb = openpyxl.load_workbook(path)
    ws = wb.active

    signal_fill   = PatternFill("solid", start_color="FFD700")
    header_fill   = PatternFill("solid", start_color="1F4E79")
    header_font   = Font(bold=True, color="FFFFFF")
    center        = Alignment(horizontal="center")

    for cell in ws[1]:
        cell.fill      = header_fill
        cell.font      = header_font
        cell.alignment = center

    # Column index of "is_signal"
    col_names = [cell.value for cell in ws[1]]
    sig_col   = col_names.index("is_signal") + 1 if "is_signal" in col_names else None

    if sig_col:
        for row in ws.iter_rows(min_row=2):
            if row[sig_col - 1].value is True:
                for cell in row:
                    cell.fill = signal_fill

    ws.freeze_panes = "A2"
    for col in ws.columns:
        ws.column_dimensions[col[0].column_letter].width = 18

    wb.save(path)
    logger.info("Signal report saved → %s", path)
