"""
src/eda/visualize.py
─────────────────────
Exploratory Data Analysis plots for FAERS data.

All public functions:
  • save the figure to ``figures_dir``
  • return the ``matplotlib.figure.Figure`` object

Usage
─────
    from src.eda.visualize import run_eda
    run_eda(drug_df, drug_name="aspirin", figures_dir="reports/figures")
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)

# Consistent style
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)
plt.rcParams["figure.dpi"] = 120


# ──────────────────────────────────────────────────────────────────
# Orchestrator
# ──────────────────────────────────────────────────────────────────

def run_eda(
    df:          pd.DataFrame,
    drug_name:   str,
    figures_dir: str | Path = "reports/figures",
    top_n:       int        = 20,
) -> None:
    """
    Generate and save the full EDA suite for *drug_name*.

    Parameters
    ----------
    df : pd.DataFrame
        Processed FAERS DataFrame (output of ETL pipeline).
    drug_name : str
        Used only for plot titles and file-name prefixes.
    figures_dir : str | Path
        Directory to save PNG files.
    top_n : int
        How many top items to show in bar charts.
    """
    out = Path(figures_dir)
    out.mkdir(parents=True, exist_ok=True)
    slug = drug_name.lower().replace(" ", "_")

    logger.info("Running EDA for '%s' (%d rows) …", drug_name, len(df))

    _plot_reports_per_year(df, drug_name, out / f"{slug}_reports_per_year.png")
    _plot_seriousness(df, drug_name, out / f"{slug}_seriousness.png")
    _plot_sex_distribution(df, drug_name, out / f"{slug}_sex.png")
    _plot_age_group(df, drug_name, out / f"{slug}_age_group.png")
    _plot_top_reactions(df, drug_name, out / f"{slug}_top_reactions.png", top_n)
    _plot_top_soc(df, drug_name, out / f"{slug}_top_soc.png")
    _plot_outcomes(df, drug_name, out / f"{slug}_outcomes.png")
    _plot_serious_by_soc(df, drug_name, out / f"{slug}_serious_by_soc.png")

    logger.info("EDA done — figures saved to %s", out)


# ──────────────────────────────────────────────────────────────────
# Individual plots
# ──────────────────────────────────────────────────────────────────

def _plot_reports_per_year(df: pd.DataFrame, drug: str, path: Path) -> plt.Figure:
    if "year" not in df.columns:
        df = df.copy()
        df["year"] = pd.to_datetime(df.get("receive_date"), errors="coerce").dt.year

    yearly = (
        df.drop_duplicates("report_id")
          .groupby("year")
          .size()
          .reset_index(name="count")
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(yearly["year"], yearly["count"], color="#4C72B0", edgecolor="white")
    ax.set_title(f"Reports per year — {drug}", fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of reports")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    logger.info("  Saved %s", path)
    return fig


def _plot_seriousness(df: pd.DataFrame, drug: str, path: Path) -> plt.Figure:
    counts = df.drop_duplicates("report_id")["serious"].map({1: "Serious", 2: "Non-serious"}).value_counts()
    fig, ax = plt.subplots(figsize=(5, 5))
    colors = ["#DD4949", "#4C72B0"]
    ax.pie(counts, labels=counts.index, autopct="%1.1f%%", colors=colors,
           startangle=90, wedgeprops=dict(edgecolor="white"))
    ax.set_title(f"Report seriousness — {drug}", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return fig


def _plot_sex_distribution(df: pd.DataFrame, drug: str, path: Path) -> plt.Figure:
    sex_map = {1: "Male", 2: "Female"}
    counts  = (
        df.drop_duplicates("report_id")["patient_sex"]
          .map(sex_map)
          .dropna()
          .value_counts()
    )
    fig, ax = plt.subplots(figsize=(5, 4))
    counts.plot.bar(ax=ax, color=["#4C72B0", "#DD8452"], edgecolor="white")
    ax.set_title(f"Sex distribution — {drug}", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Reports")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return fig


def _plot_age_group(df: pd.DataFrame, drug: str, path: Path) -> plt.Figure:
    age_labels = {
        1: "Neonate (0-28d)",
        2: "Infant (>28d-2y)",
        3: "Child (2-11y)",
        4: "Adolescent (12-17y)",
        5: "Adult (18-64y)",
        6: "Elderly (65+y)",
    }
    counts = (
        df.drop_duplicates("report_id")["patient_age_group"]
          .map(age_labels)
          .dropna()
          .value_counts()
          .reindex(age_labels.values())
          .dropna()
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    counts.plot.bar(ax=ax, color="#55A868", edgecolor="white")
    ax.set_title(f"Patient age group — {drug}", fontweight="bold")
    ax.set_xlabel("")
    ax.set_ylabel("Reports")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return fig


def _plot_top_reactions(df: pd.DataFrame, drug: str, path: Path, top_n: int) -> plt.Figure:
    counts = df["reaction"].value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(10, 6))
    counts[::-1].plot.barh(ax=ax, color="#4C72B0", edgecolor="white")
    ax.set_title(f"Top {top_n} adverse reactions — {drug}", fontweight="bold")
    ax.set_xlabel("Reports")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return fig


def _plot_top_soc(df: pd.DataFrame, drug: str, path: Path) -> plt.Figure:
    if "reaction_soc" not in df.columns:
        logger.warning("'reaction_soc' column missing — skipping SOC plot.")
        return plt.figure()

    counts = (
        df[df["reaction_soc"] != "Other / Not Mapped"]["reaction_soc"]
          .value_counts()
    )
    palette = sns.color_palette("tab20", len(counts))
    fig, ax = plt.subplots(figsize=(10, 6))
    counts[::-1].plot.barh(ax=ax, color=palette[::-1], edgecolor="white")
    ax.set_title(f"System Organ Class (SOC) distribution — {drug}", fontweight="bold")
    ax.set_xlabel("Reports")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return fig


def _plot_outcomes(df: pd.DataFrame, drug: str, path: Path) -> plt.Figure:
    outcome_cols = {
        "serious_death":       "Death",
        "serious_hosp":        "Hospitalisation",
        "serious_life_threat": "Life-threatening",
        "serious_disability":  "Disability",
        "serious_other":       "Other serious",
    }
    cols  = [c for c in outcome_cols if c in df.columns]
    uniq  = df.drop_duplicates("report_id")
    vals  = {outcome_cols[c]: uniq[c].sum() for c in cols}
    names = list(vals.keys())
    cnts  = list(vals.values())

    palette = ["#C44E52", "#DD8452", "#937860", "#8172B2", "#4C72B0"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(names[::-1], cnts[::-1], color=palette[::-1], edgecolor="white")
    ax.set_title(f"Serious outcome types — {drug}", fontweight="bold")
    ax.set_xlabel("Reports")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return fig


def _plot_serious_by_soc(df: pd.DataFrame, drug: str, path: Path) -> plt.Figure:
    if "reaction_soc" not in df.columns or "is_serious" not in df.columns:
        return plt.figure()

    soc_serious = (
        df.groupby("reaction_soc")["is_serious"]
          .mean()
          .sort_values(ascending=False)
          .drop("Other / Not Mapped", errors="ignore")
          .head(15)
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    soc_serious[::-1].plot.barh(ax=ax, color="#C44E52", edgecolor="white")
    ax.set_title(f"Seriousness rate by SOC — {drug}", fontweight="bold")
    ax.set_xlabel("Proportion serious")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.axvline(soc_serious.mean(), color="navy", linestyle="--",
               linewidth=1.5, label=f"Mean {soc_serious.mean():.1%}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return fig
