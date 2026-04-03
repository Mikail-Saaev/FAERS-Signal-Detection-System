"""
src/models/train.py
────────────────────
Train and evaluate two severity-prediction classifiers:

  1. Random Forest  (sklearn)
  2. XGBoost        (xgboost)

Target: ``is_serious`` — predicts whether an adverse event report
will be classified as serious (hospitalisation, death, etc.).

Outputs (saved to models_output/):
  • random_forest.pkl
  • xgboost.pkl
  • training_report.txt
  • feature_importance.png
  • roc_curves.png
"""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    average_precision_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.utils.class_weight import compute_class_weight

try:
    from xgboost import XGBClassifier
    _XGB_AVAILABLE = True
except ImportError:
    _XGB_AVAILABLE = False
    logging.getLogger(__name__).warning(
        "xgboost not installed — XGBoost model will be skipped. "
        "Install with: pip install xgboost"
    )

from src.models.features import build_features, FEATURE_COLS

logger = logging.getLogger(__name__)

sns.set_theme(style="whitegrid", font_scale=1.1)


# ──────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────

def train_and_evaluate(
    df:          pd.DataFrame,
    models_dir:  str = "models_output",
    figures_dir: str = "reports/figures",
    test_size:   float = 0.20,
    random_state: int  = 42,
    cv_folds:    int   = 5,
    rf_params:   Optional[dict] = None,
    xgb_params:  Optional[dict] = None,
) -> dict:
    """
    Full training pipeline.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned FAERS DataFrame (output of ETL pipeline).
    models_dir : str
        Directory to save trained models and reports.
    figures_dir : str
        Directory to save PNG figures.
    test_size : float
        Fraction of data used for evaluation.
    random_state : int
    cv_folds : int
        Number of folds for cross-validation.
    rf_params : dict, optional
        Override defaults for RandomForestClassifier.
    xgb_params : dict, optional
        Override defaults for XGBClassifier.

    Returns
    -------
    dict  { model_name: {"auc": float, "ap": float, "cv_auc": float} }
    """
    Path(models_dir).mkdir(parents=True, exist_ok=True)
    Path(figures_dir).mkdir(parents=True, exist_ok=True)

    # ── Feature engineering ────────────────────────────────────
    logger.info("Building feature matrix …")
    X, y, encoders = build_features(df, fit_encoders=True,
                                    encoder_path=f"{models_dir}/label_encoders.pkl")

    # ── Train / test split (stratified) ───────────────────────
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size    = test_size,
        random_state = random_state,
        stratify     = y,
    )
    logger.info(
        "Train size: %d | Test size: %d | Positive rate: %.1f%%",
        len(y_train), len(y_test), 100 * y_test.mean(),
    )

    # ── Class weights (to handle imbalance) ───────────────────
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    cw      = dict(zip(classes, weights))

    # ── Define models ─────────────────────────────────────────
    _rf_defaults = dict(
        n_estimators    = 200,
        max_depth       = 10,
        min_samples_leaf= 5,
        n_jobs          = -1,
        random_state     = random_state,
        class_weight     = cw,
    )
    if rf_params:
        _rf_defaults.update(rf_params)

    models_to_train: list[tuple[str, object]] = [
        ("random_forest", RandomForestClassifier(**_rf_defaults)),
    ]

    if _XGB_AVAILABLE:
        scale_pos = cw.get(0, 1) / cw.get(1, 1)
        _xgb_defaults = dict(
            n_estimators     = 200,
            max_depth        = 6,
            learning_rate    = 0.05,
            subsample        = 0.8,
            colsample_bytree = 0.8,
            use_label_encoder= False,
            eval_metric       = "logloss",
            random_state      = random_state,
            scale_pos_weight  = scale_pos,
        )
        if xgb_params:
            _xgb_defaults.update(xgb_params)
        models_to_train.append(("xgboost", XGBClassifier(**_xgb_defaults)))

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    results: dict  = {}
    report_lines   = []
    all_roc_data   = {}

    for name, model in models_to_train:
        logger.info("Training %s …", name)

        # Cross-validation AUC
        cv_aucs = cross_val_score(model, X_train, y_train,
                                  cv=cv, scoring="roc_auc", n_jobs=-1)
        logger.info("  CV AUC: %.4f ± %.4f", cv_aucs.mean(), cv_aucs.std())

        # Final fit on full train set
        model.fit(X_train, y_train)

        # Evaluate on test set
        y_prob = model.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        auc  = roc_auc_score(y_test, y_prob)
        ap   = average_precision_score(y_test, y_prob)
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        results[name] = {
            "auc":    round(auc,  4),
            "ap":     round(ap,   4),
            "cv_auc": round(cv_aucs.mean(), 4),
            "cv_std": round(cv_aucs.std(),  4),
        }
        all_roc_data[name] = (fpr, tpr, auc)

        # Text report
        report_lines += [
            f"\n{'='*60}",
            f"  {name.upper()}",
            f"{'='*60}",
            f"  Test AUC  : {auc:.4f}",
            f"  Test AP   : {ap:.4f}",
            f"  CV AUC    : {cv_aucs.mean():.4f} ± {cv_aucs.std():.4f}",
            "",
            "  Classification Report (threshold 0.5):",
            classification_report(y_test, y_pred, target_names=["Non-serious", "Serious"]),
        ]

        # Save model
        model_path = f"{models_dir}/{name}.pkl"
        with open(model_path, "wb") as fh:
            pickle.dump(model, fh)
        logger.info("  Model saved → %s", model_path)

    # ── Save training report ───────────────────────────────────
    report_path = f"{models_dir}/training_report.txt"
    Path(report_path).write_text("\n".join(report_lines))
    logger.info("Training report saved → %s", report_path)

    results_path = f"{models_dir}/results.json"
    Path(results_path).write_text(json.dumps(results, indent=2))

    # ── Figures ────────────────────────────────────────────────
    _plot_roc_curves(all_roc_data, figures_dir)
    _plot_feature_importance(models_to_train, X_train, figures_dir)
    _plot_confusion_matrices(models_to_train, X_test, y_test, figures_dir)

    logger.info("Training complete. Results:\n%s", json.dumps(results, indent=2))
    return results


# ──────────────────────────────────────────────────────────────────
# Plot helpers
# ──────────────────────────────────────────────────────────────────

def _plot_roc_curves(roc_data: dict, figures_dir: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    colors  = ["#4C72B0", "#DD4949", "#55A868", "#937860"]

    for (name, (fpr, tpr, auc)), color in zip(roc_data.items(), colors):
        ax.plot(fpr, tpr, lw=2, color=color,
                label=f"{name.replace('_', ' ').title()} (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.2)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Severity Prediction", fontweight="bold")
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = f"{figures_dir}/roc_curves.png"
    fig.savefig(path)
    plt.close(fig)
    logger.info("ROC curves saved → %s", path)


def _plot_feature_importance(
    models: list[tuple[str, object]],
    X_train: pd.DataFrame,
    figures_dir: str,
) -> None:
    for name, model in models:
        if not hasattr(model, "feature_importances_"):
            continue

        importances = model.feature_importances_
        feat_imp    = (
            pd.Series(importances, index=X_train.columns)
              .sort_values(ascending=True)
        )

        fig, ax = plt.subplots(figsize=(7, 5))
        feat_imp.plot.barh(ax=ax, color="#4C72B0", edgecolor="white")
        ax.set_title(f"Feature Importance — {name.replace('_', ' ').title()}",
                     fontweight="bold")
        ax.set_xlabel("Importance")
        fig.tight_layout()
        path = f"{figures_dir}/feature_importance_{name}.png"
        fig.savefig(path)
        plt.close(fig)
        logger.info("Feature importance plot → %s", path)


def _plot_confusion_matrices(
    models:     list[tuple[str, object]],
    X_test:     pd.DataFrame,
    y_test:     pd.Series,
    figures_dir: str,
) -> None:
    fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4))
    if len(models) == 1:
        axes = [axes]

    for ax, (name, model) in zip(axes, models):
        y_pred = model.predict(X_test)
        cm     = confusion_matrix(y_test, y_pred)
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Non-serious", "Serious"],
                    yticklabels=["Non-serious", "Serious"],
                    ax=ax)
        ax.set_title(name.replace("_", " ").title())
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    fig.suptitle("Confusion Matrices", fontweight="bold", y=1.02)
    fig.tight_layout()
    path = f"{figures_dir}/confusion_matrices.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    logger.info("Confusion matrices → %s", path)


# ──────────────────────────────────────────────────────────────────
# Inference helper
# ──────────────────────────────────────────────────────────────────

def predict_severity(
    df:         pd.DataFrame,
    model_path: str = "models_output/random_forest.pkl",
) -> pd.Series:
    """
    Predict seriousness probability for new data.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame in the same format as ETL output.
    model_path : str
        Path to a saved .pkl model.

    Returns
    -------
    pd.Series  — float probabilities (0-1) of being serious.
    """
    X, _, _ = build_features(df, fit_encoders=False)
    with open(model_path, "rb") as fh:
        model = pickle.load(fh)
    return pd.Series(model.predict_proba(X)[:, 1], name="p_serious")
