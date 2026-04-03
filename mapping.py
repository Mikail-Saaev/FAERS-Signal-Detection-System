"""
src/meddra/mapping.py
─────────────────────
Maps MedDRA Preferred Terms (PT) to their System Organ Class (SOC).

The full MedDRA dictionary requires a licence from MSSO.  This module
ships a curated subset (~300 common PTs) that covers the majority of
terms seen in FAERS reports.  Unmapped terms receive the SOC label
"Other / Not Mapped".

SOC list (ICH E2B standard, publicly documented):
  https://www.meddra.org/how-to-use/basics/hierarchy
"""

from __future__ import annotations

import logging
from functools import lru_cache

import pandas as pd

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────
# PT → SOC mapping  (upper-cased keys for fast lookup)
# ──────────────────────────────────────────────────────────────────

_PT_TO_SOC: dict[str, str] = {
    # ── Cardiac disorders ────────────────────────────────────────
    "ATRIAL FIBRILLATION":              "Cardiac disorders",
    "CARDIAC ARREST":                   "Cardiac disorders",
    "CARDIAC FAILURE":                  "Cardiac disorders",
    "CARDIAC FAILURE CONGESTIVE":       "Cardiac disorders",
    "MYOCARDIAL INFARCTION":            "Cardiac disorders",
    "ACUTE MYOCARDIAL INFARCTION":      "Cardiac disorders",
    "TACHYCARDIA":                      "Cardiac disorders",
    "BRADYCARDIA":                      "Cardiac disorders",
    "PALPITATIONS":                     "Cardiac disorders",
    "ANGINA PECTORIS":                  "Cardiac disorders",
    "VENTRICULAR TACHYCARDIA":          "Cardiac disorders",
    "ATRIAL FLUTTER":                   "Cardiac disorders",
    "QT PROLONGATION":                  "Cardiac disorders",
    "ELECTROCARDIOGRAM QT PROLONGED":   "Cardiac disorders",
    "VENTRICULAR FIBRILLATION":         "Cardiac disorders",
    "CORONARY ARTERY DISEASE":          "Cardiac disorders",
    "SUPRAVENTRICULAR TACHYCARDIA":     "Cardiac disorders",
    "SINUS TACHYCARDIA":                "Cardiac disorders",
    "CARDIOMEGALY":                     "Cardiac disorders",
    "CARDIOMYOPATHY":                   "Cardiac disorders",
    "CARDIAC DISORDER":                 "Cardiac disorders",

    # ── Gastrointestinal disorders ───────────────────────────────
    "NAUSEA":                           "Gastrointestinal disorders",
    "VOMITING":                         "Gastrointestinal disorders",
    "DIARRHOEA":                        "Gastrointestinal disorders",
    "DIARRHEA":                         "Gastrointestinal disorders",
    "CONSTIPATION":                     "Gastrointestinal disorders",
    "ABDOMINAL PAIN":                   "Gastrointestinal disorders",
    "ABDOMINAL PAIN UPPER":             "Gastrointestinal disorders",
    "ABDOMINAL PAIN LOWER":             "Gastrointestinal disorders",
    "GASTROINTESTINAL HAEMORRHAGE":     "Gastrointestinal disorders",
    "GASTROINTESTINAL HEMORRHAGE":      "Gastrointestinal disorders",
    "PANCREATITIS":                     "Gastrointestinal disorders",
    "COLITIS":                          "Gastrointestinal disorders",
    "GASTRITIS":                        "Gastrointestinal disorders",
    "DYSPEPSIA":                        "Gastrointestinal disorders",
    "FLATULENCE":                       "Gastrointestinal disorders",
    "GASTROINTESTINAL DISORDER":        "Gastrointestinal disorders",
    "ENTEROCOLITIS":                    "Gastrointestinal disorders",
    "INTESTINAL OBSTRUCTION":           "Gastrointestinal disorders",
    "MELENA":                           "Gastrointestinal disorders",
    "HAEMATEMESIS":                     "Gastrointestinal disorders",
    "OESOPHAGEAL DISORDER":             "Gastrointestinal disorders",
    "PEPTIC ULCER":                     "Gastrointestinal disorders",
    "DUODENAL ULCER":                   "Gastrointestinal disorders",
    "RECTAL HAEMORRHAGE":               "Gastrointestinal disorders",
    "COLITIS ULCERATIVE":               "Gastrointestinal disorders",

    # ── Nervous system disorders ─────────────────────────────────
    "HEADACHE":                         "Nervous system disorders",
    "DIZZINESS":                        "Nervous system disorders",
    "CONVULSION":                       "Nervous system disorders",
    "TREMOR":                           "Nervous system disorders",
    "SOMNOLENCE":                       "Nervous system disorders",
    "PARAESTHESIA":                     "Nervous system disorders",
    "NEUROPATHY PERIPHERAL":            "Nervous system disorders",
    "CEREBROVASCULAR ACCIDENT":         "Nervous system disorders",
    "STROKE":                           "Nervous system disorders",
    "SYNCOPE":                          "Nervous system disorders",
    "AMNESIA":                          "Nervous system disorders",
    "COGNITIVE DISORDER":               "Nervous system disorders",
    "SEIZURE":                          "Nervous system disorders",
    "ENCEPHALOPATHY":                   "Nervous system disorders",
    "TRANSIENT ISCHAEMIC ATTACK":       "Nervous system disorders",
    "LETHARGY":                         "Nervous system disorders",
    "PERIPHERAL NEUROPATHY":            "Nervous system disorders",
    "MIGRAINE":                         "Nervous system disorders",
    "HYPOAESTHESIA":                    "Nervous system disorders",
    "ATAXIA":                           "Nervous system disorders",
    "NEURALGIA":                        "Nervous system disorders",
    "ALTERED STATE OF CONSCIOUSNESS":   "Nervous system disorders",
    "LOSS OF CONSCIOUSNESS":            "Nervous system disorders",

    # ── Infections and infestations ──────────────────────────────
    "PNEUMONIA":                        "Infections and infestations",
    "URINARY TRACT INFECTION":          "Infections and infestations",
    "SEPSIS":                           "Infections and infestations",
    "INFECTION":                        "Infections and infestations",
    "INFLUENZA":                        "Infections and infestations",
    "NASOPHARYNGITIS":                  "Infections and infestations",
    "UPPER RESPIRATORY TRACT INFECTION":"Infections and infestations",
    "CELLULITIS":                       "Infections and infestations",
    "HERPES ZOSTER":                    "Infections and infestations",
    "COVID-19":                         "Infections and infestations",
    "BACTERAEMIA":                      "Infections and infestations",
    "SEPTIC SHOCK":                     "Infections and infestations",
    "OSTEOMYELITIS":                    "Infections and infestations",
    "CANDIDA INFECTION":                "Infections and infestations",

    # ── Respiratory disorders ────────────────────────────────────
    "DYSPNOEA":                         "Respiratory, thoracic and mediastinal disorders",
    "DYSPNEA":                          "Respiratory, thoracic and mediastinal disorders",
    "COUGH":                            "Respiratory, thoracic and mediastinal disorders",
    "PULMONARY EMBOLISM":               "Respiratory, thoracic and mediastinal disorders",
    "RESPIRATORY FAILURE":              "Respiratory, thoracic and mediastinal disorders",
    "BRONCHOSPASM":                     "Respiratory, thoracic and mediastinal disorders",
    "PULMONARY FIBROSIS":               "Respiratory, thoracic and mediastinal disorders",
    "RESPIRATORY DISTRESS":             "Respiratory, thoracic and mediastinal disorders",
    "INTERSTITIAL LUNG DISEASE":        "Respiratory, thoracic and mediastinal disorders",
    "PLEURAL EFFUSION":                 "Respiratory, thoracic and mediastinal disorders",
    "EPISTAXIS":                        "Respiratory, thoracic and mediastinal disorders",
    "ACUTE RESPIRATORY DISTRESS SYNDROME": "Respiratory, thoracic and mediastinal disorders",

    # ── Musculoskeletal disorders ────────────────────────────────
    "ARTHRALGIA":                       "Musculoskeletal and connective tissue disorders",
    "MYALGIA":                          "Musculoskeletal and connective tissue disorders",
    "BACK PAIN":                        "Musculoskeletal and connective tissue disorders",
    "PAIN IN EXTREMITY":                "Musculoskeletal and connective tissue disorders",
    "MUSCLE WEAKNESS":                  "Musculoskeletal and connective tissue disorders",
    "RHABDOMYOLYSIS":                   "Musculoskeletal and connective tissue disorders",
    "BONE FRACTURE":                    "Musculoskeletal and connective tissue disorders",
    "JOINT SWELLING":                   "Musculoskeletal and connective tissue disorders",
    "MUSCULOSKELETAL PAIN":             "Musculoskeletal and connective tissue disorders",
    "MUSCLE SPASMS":                    "Musculoskeletal and connective tissue disorders",
    "OSTEOPOROSIS":                     "Musculoskeletal and connective tissue disorders",
    "TENDON RUPTURE":                   "Musculoskeletal and connective tissue disorders",

    # ── Skin and subcutaneous tissue disorders ───────────────────
    "RASH":                             "Skin and subcutaneous tissue disorders",
    "PRURITUS":                         "Skin and subcutaneous tissue disorders",
    "URTICARIA":                        "Skin and subcutaneous tissue disorders",
    "ALOPECIA":                         "Skin and subcutaneous tissue disorders",
    "DERMATITIS":                       "Skin and subcutaneous tissue disorders",
    "SKIN DISCOLOURATION":              "Skin and subcutaneous tissue disorders",
    "ERYTHEMA":                         "Skin and subcutaneous tissue disorders",
    "STEVENS-JOHNSON SYNDROME":         "Skin and subcutaneous tissue disorders",
    "TOXIC EPIDERMAL NECROLYSIS":       "Skin and subcutaneous tissue disorders",
    "HYPERHIDROSIS":                    "Skin and subcutaneous tissue disorders",
    "ANGIOEDEMA":                       "Skin and subcutaneous tissue disorders",
    "ECCHYMOSIS":                       "Skin and subcutaneous tissue disorders",
    "DERMATITIS ALLERGIC":              "Skin and subcutaneous tissue disorders",

    # ── Metabolism and nutrition disorders ───────────────────────
    "HYPOGLYCAEMIA":                    "Metabolism and nutrition disorders",
    "HYPOGLYCEMIA":                     "Metabolism and nutrition disorders",
    "HYPERGLYCAEMIA":                   "Metabolism and nutrition disorders",
    "HYPERGLYCEMIA":                    "Metabolism and nutrition disorders",
    "HYPONATRAEMIA":                    "Metabolism and nutrition disorders",
    "HYPONATREMIA":                     "Metabolism and nutrition disorders",
    "HYPERKALAEMIA":                    "Metabolism and nutrition disorders",
    "HYPOKALAEMIA":                     "Metabolism and nutrition disorders",
    "DEHYDRATION":                      "Metabolism and nutrition disorders",
    "WEIGHT DECREASED":                 "Metabolism and nutrition disorders",
    "WEIGHT INCREASED":                 "Metabolism and nutrition disorders",
    "ANOREXIA":                         "Metabolism and nutrition disorders",
    "DIABETES MELLITUS":                "Metabolism and nutrition disorders",
    "GOUT":                             "Metabolism and nutrition disorders",
    "ACIDOSIS":                         "Metabolism and nutrition disorders",

    # ── Blood and lymphatic system disorders ─────────────────────
    "ANAEMIA":                          "Blood and lymphatic system disorders",
    "ANEMIA":                           "Blood and lymphatic system disorders",
    "THROMBOCYTOPENIA":                 "Blood and lymphatic system disorders",
    "LEUCOPENIA":                       "Blood and lymphatic system disorders",
    "NEUTROPENIA":                      "Blood and lymphatic system disorders",
    "COAGULOPATHY":                     "Blood and lymphatic system disorders",
    "DEEP VEIN THROMBOSIS":             "Blood and lymphatic system disorders",
    "DISSEMINATED INTRAVASCULAR COAGULATION": "Blood and lymphatic system disorders",
    "PANCYTOPENIA":                     "Blood and lymphatic system disorders",
    "APLASTIC ANAEMIA":                 "Blood and lymphatic system disorders",
    "LYMPHADENOPATHY":                  "Blood and lymphatic system disorders",

    # ── Hepatobiliary disorders ───────────────────────────────────
    "HEPATITIS":                        "Hepatobiliary disorders",
    "LIVER INJURY":                     "Hepatobiliary disorders",
    "JAUNDICE":                         "Hepatobiliary disorders",
    "HEPATIC FAILURE":                  "Hepatobiliary disorders",
    "CHOLESTASIS":                      "Hepatobiliary disorders",
    "HEPATOTOXICITY":                   "Hepatobiliary disorders",
    "LIVER DISORDER":                   "Hepatobiliary disorders",
    "HEPATOCELLULAR INJURY":            "Hepatobiliary disorders",
    "HEPATIC FUNCTION ABNORMAL":        "Hepatobiliary disorders",
    "HEPATIC NECROSIS":                 "Hepatobiliary disorders",
    "DRUG-INDUCED LIVER INJURY":        "Hepatobiliary disorders",

    # ── Renal and urinary disorders ───────────────────────────────
    "RENAL FAILURE":                    "Renal and urinary disorders",
    "RENAL IMPAIRMENT":                 "Renal and urinary disorders",
    "PROTEINURIA":                      "Renal and urinary disorders",
    "HAEMATURIA":                       "Renal and urinary disorders",
    "ACUTE KIDNEY INJURY":              "Renal and urinary disorders",
    "RENAL DISORDER":                   "Renal and urinary disorders",
    "CHRONIC KIDNEY DISEASE":           "Renal and urinary disorders",
    "RENAL FAILURE ACUTE":              "Renal and urinary disorders",
    "RENAL FAILURE CHRONIC":            "Renal and urinary disorders",
    "URINARY RETENTION":                "Renal and urinary disorders",

    # ── Psychiatric disorders ─────────────────────────────────────
    "DEPRESSION":                       "Psychiatric disorders",
    "ANXIETY":                          "Psychiatric disorders",
    "INSOMNIA":                         "Psychiatric disorders",
    "HALLUCINATION":                    "Psychiatric disorders",
    "SUICIDAL IDEATION":                "Psychiatric disorders",
    "CONFUSION":                        "Psychiatric disorders",
    "AGITATION":                        "Psychiatric disorders",
    "PSYCHOSIS":                        "Psychiatric disorders",
    "DISORIENTATION":                   "Psychiatric disorders",
    "MOOD ALTERED":                     "Psychiatric disorders",
    "COMPLETED SUICIDE":                "Psychiatric disorders",

    # ── Vascular disorders ────────────────────────────────────────
    "HYPERTENSION":                     "Vascular disorders",
    "HYPOTENSION":                      "Vascular disorders",
    "THROMBOSIS":                       "Vascular disorders",
    "HAEMORRHAGE":                      "Vascular disorders",
    "HEMORRHAGE":                       "Vascular disorders",
    "PERIPHERAL VASCULAR DISORDER":     "Vascular disorders",
    "SHOCK":                            "Vascular disorders",
    "VASCULITIS":                       "Vascular disorders",
    "HOT FLUSH":                        "Vascular disorders",

    # ── General disorders ─────────────────────────────────────────
    "FATIGUE":                          "General disorders and administration site conditions",
    "PYREXIA":                          "General disorders and administration site conditions",
    "FEVER":                            "General disorders and administration site conditions",
    "PAIN":                             "General disorders and administration site conditions",
    "OEDEMA":                           "General disorders and administration site conditions",
    "OEDEMA PERIPHERAL":                "General disorders and administration site conditions",
    "ASTHENIA":                         "General disorders and administration site conditions",
    "DEATH":                            "General disorders and administration site conditions",
    "MALAISE":                          "General disorders and administration site conditions",
    "DRUG INEFFECTIVE":                 "General disorders and administration site conditions",
    "CONDITION AGGRAVATED":             "General disorders and administration site conditions",
    "FACE OEDEMA":                      "General disorders and administration site conditions",
    "CHILLS":                           "General disorders and administration site conditions",
    "INFLUENZA LIKE ILLNESS":           "General disorders and administration site conditions",

    # ── Investigations ────────────────────────────────────────────
    "BLOOD PRESSURE INCREASED":         "Investigations",
    "ALANINE AMINOTRANSFERASE INCREASED":"Investigations",
    "ASPARTATE AMINOTRANSFERASE INCREASED":"Investigations",
    "CREATININE INCREASED":             "Investigations",
    "WEIGHT DECREASED":                 "Investigations",
    "ELECTROCARDIOGRAM ABNORMAL":       "Investigations",
    "BLOOD GLUCOSE INCREASED":          "Investigations",
    "HAEMOGLOBIN DECREASED":            "Investigations",
    "PLATELET COUNT DECREASED":         "Investigations",
    "WHITE BLOOD CELL COUNT DECREASED": "Investigations",
    "INTERNATIONAL NORMALISED RATIO INCREASED": "Investigations",
    "TROPONIN INCREASED":               "Investigations",

    # ── Immune system disorders ───────────────────────────────────
    "ANAPHYLACTIC REACTION":            "Immune system disorders",
    "ANAPHYLAXIS":                      "Immune system disorders",
    "HYPERSENSITIVITY":                 "Immune system disorders",
    "DRUG HYPERSENSITIVITY":            "Immune system disorders",
    "DRUG ALLERGY":                     "Immune system disorders",
    "SERUM SICKNESS":                   "Immune system disorders",

    # ── Injury, poisoning and procedural complications ────────────
    "DRUG OVERDOSE":                    "Injury, poisoning and procedural complications",
    "FALL":                             "Injury, poisoning and procedural complications",
    "CONTUSION":                        "Injury, poisoning and procedural complications",
    "MEDICATION ERROR":                 "Injury, poisoning and procedural complications",
    "DRUG INTERACTION":                 "Injury, poisoning and procedural complications",
    "ACCIDENTAL OVERDOSE":              "Injury, poisoning and procedural complications",
}

_UNKNOWN_SOC = "Other / Not Mapped"


@lru_cache(maxsize=4096)
def pt_to_soc(pt: str) -> str:
    """Return the SOC for a MedDRA Preferred Term (case-insensitive)."""
    return _PT_TO_SOC.get(pt.upper().strip(), _UNKNOWN_SOC)


def add_soc_column(
    df: pd.DataFrame,
    reaction_col: str = "reaction",
    soc_col:      str = "reaction_soc",
) -> pd.DataFrame:
    """Add a *reaction_soc* column to *df* by mapping *reaction_col* through the SOC dictionary."""
    df = df.copy()
    df[soc_col] = df[reaction_col].fillna("").map(pt_to_soc)

    mapped   = (df[soc_col] != _UNKNOWN_SOC).sum()
    total    = len(df)
    pct      = 100 * mapped / total if total else 0
    logger.info(
        "MedDRA SOC mapping: %d / %d rows mapped (%.1f %%). "
        "Unmapped → '%s'.",
        mapped, total, pct, _UNKNOWN_SOC,
    )
    return df


def soc_categories() -> list[str]:
    """Return all known SOC category names."""
    return sorted({v for v in _PT_TO_SOC.values()})
