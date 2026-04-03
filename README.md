# FAERS Signal Detection System

> **Pharmacovigilance pipeline** — detect drug safety signals in the FDA Adverse Event Reporting System (FAERS) using statistical disproportionality analysis and machine learning.

---

## Overview

This project implements an end-to-end pharmacovigilance signal detection system in four stages:

| Step | Module | Description |
|---|---|---|
| 1 · ETL | `src/etl/` | Download FAERS data via openFDA API, normalise drug names with RxNorm, map reactions to MedDRA SOC |
| 2 · EDA | `src/eda/` | Exploratory analysis — report trends, patient demographics, top reactions by SOC |
| 3 · Signals | `src/signals/` | Disproportionality analysis: **PRR**, **ROR**, **IC** with confidence intervals |
| 4 · ML | `src/models/` | Predict report seriousness with **Random Forest** and **XGBoost** |

---

## Architecture

```
faers-signal-detection/
├── main.py                          ← CLI entry point
├── config.yaml                      ← All tuneable parameters
├── requirements.txt
├── src/
│   ├── etl/
│   │   ├── download.py              ← openFDA API client (pagination, rate-limiting)
│   │   ├── normalize.py             ← RxNorm drug-name normalisation + cache
│   │   └── pipeline.py             ← Orchestrates ETL, saves Parquet files
│   ├── meddra/
│   │   └── mapping.py              ← PT → System Organ Class (SOC) dictionary (~300 terms)
│   ├── eda/
│   │   └── visualize.py            ← 8 matplotlib/seaborn plots
│   ├── signals/
│   │   └── disproportionality.py   ← PRR · ROR · IC with CI · signal calling · Excel report
│   └── models/
│       ├── features.py             ← Feature engineering + LabelEncoder persistence
│       └── train.py                ← RF + XGBoost · CV · ROC · feature importance
├── data/                            ← Downloaded / processed data (gitignored)
├── models_output/                   ← Saved models and training reports (gitignored)
└── reports/figures/                 ← Generated PNG plots (gitignored)
```

---

## Quick Start

### 1. Install dependencies

```bash
git clone https://github.com/your-username/faers-signal-detection.git
cd faers-signal-detection
pip install -r requirements.txt
```

### 2. Run the full pipeline for a drug

```bash
python main.py --drug aspirin --steps all --limit 10000
```

This will:
- Download up to 10 000 FAERS reports mentioning aspirin (2015–2023)
- Normalise drug names via the RxNorm REST API
- Map MedDRA reactions to System Organ Classes
- Generate 8 EDA plots in `reports/figures/`
- Compute PRR / ROR / IC signals and save an Excel report
- Train Random Forest + XGBoost severity classifiers

### 3. Run individual steps

```bash
# ETL only (download + normalise)
python main.py --drug metformin --steps etl --limit 5000

# EDA on already-downloaded data
python main.py --drug metformin --steps eda

# Signal detection
python main.py --drug metformin --steps signals

# ML training
python main.py --drug metformin --steps train
```

### 4. Useful flags

```bash
# Skip RxNorm API calls (offline / faster)
python main.py --drug atorvastatin --steps all --no-rxnorm

# Force re-download even if cached data exists
python main.py --drug aspirin --steps etl --force

# Use a specific year window
python main.py --drug warfarin --steps all --start-year 2018 --end-year 2022

# openFDA API key (optional, increases rate limit)
python main.py --drug aspirin --steps all --api-key YOUR_KEY
```

---

## Configuration

All parameters are in `config.yaml`. Key settings:

```yaml
signals:
  prr_threshold:  2.0    # Minimum PRR to call a signal
  chi2_threshold: 3.84   # p < 0.05 threshold (chi², df=1)
  min_cases:      3      # Minimum co-occurrence count

model:
  rf:
    n_estimators: 200
    max_depth: 10
  xgb:
    learning_rate: 0.05
    n_estimators: 200
```

---

## Signal Detection Methods

### Proportional Reporting Ratio (PRR)

```
PRR = P(event | drug) / P(event | other drugs)
```

Signal criterion (EMA): **PRR ≥ 2** AND **χ² ≥ 3.84** AND **n ≥ 3**

95 % CI:
```
exp( ln(PRR) ± 1.96 × √(b/(a·(a+b)) + d/(c·(c+d))) )
```

### Reporting Odds Ratio (ROR)

```
ROR = (a × d) / (b × c)
```

Signal criterion: **lower 95 % CI > 1**

### Information Component (IC)

Bayesian method (WHO Uppsala Monitoring Centre):

```
IC = log₂( (n_de + 0.5) / (E[n_de] + 0.5) )
```

Signal criterion: **IC lower bound (IC – 2 SD) > 0**

---

## Data Source

**FDA FAERS** (FDA Adverse Event Reporting System)

- Public API: [open.fda.gov](https://open.fda.gov/apis/drug/event/)
- No account required; optional API key for higher rate limits
- Data contains reports from patients, healthcare professionals and manufacturers
- Coverage: 2004 – present, millions of reports

**Data caveats (important for interpretation):**
- FAERS reports are spontaneous and subject to under/over-reporting bias
- A signal does **not** imply causality — it flags an association for further review
- Duplicate reports, inconsistent drug naming and incomplete data are common

---

## Machine Learning Model

The severity prediction model classifies whether a report will be labelled **serious** (hospitalisation, life-threatening event, disability, or death).

**Features:**
- Patient sex and age group
- Drug name (label-encoded, RxNorm-normalised)
- Drug role (suspect / concomitant / interacting)
- MedDRA System Organ Class of the reaction
- Year of report

**Outputs saved to `models_output/`:**
- `random_forest.pkl` — trained Random Forest
- `xgboost.pkl` — trained XGBoost
- `training_report.txt` — classification report + AUC per model
- `results.json` — numeric metrics

**Typical performance** (varies by drug and dataset size):
- AUC: 0.72 – 0.85
- The model is intended as a triage aid, not a clinical decision tool

---

## MedDRA Mapping

The `src/meddra/mapping.py` file ships a curated subset of ~300 Preferred Terms (PTs) mapped to their System Organ Class (SOC).  The full MedDRA dictionary requires a licence from [MSSO](https://www.meddra.org/). Unmapped terms are labelled `"Other / Not Mapped"`.

To extend the mapping, add entries to `_PT_TO_SOC` in `mapping.py`:

```python
"YOUR PREFERRED TERM": "Your SOC Category",
```

---

## API Key (optional)

Register at [open.fda.gov/apis/authentication](https://open.fda.gov/apis/authentication/) for a free API key.  Without a key, the rate limit is ~40 requests/minute; with a key it is ~240 requests/minute.

Pass the key via:
```bash
python main.py --drug aspirin --steps etl --api-key YOUR_KEY
# or set in environment:
export OPENFDA_API_KEY=YOUR_KEY
```

---

## Disclaimer

This project is for **research and educational purposes only**.  
It is not validated for clinical use or regulatory submission.  
Results should not be used to make medical decisions.  

FAERS data is publicly available under the FDA's open data initiative.

---

## License

MIT — see [LICENSE](LICENSE).
