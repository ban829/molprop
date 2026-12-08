"""Model training, cross-validation and evaluation.

Every model is a scikit-learn ``Pipeline`` ending in an estimator, so scaling
is fitted inside each cross-validation fold and cannot leak test statistics
into training. Candidates are compared by grouped cross-validation on the
training set only; the hold-out set is scored once, at the end.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LOGGER = logging.getLogger(__name__)

# Lower-is-better metrics, so the model comparison knows which way to sort.
MINIMISE_METRICS = {"rmse", "mae"}


@dataclass
class EvaluationResult:
    """Scores for one model on one dataset."""

    model_name: str
    task: str
    metrics: dict[str, float] = field(default_factory=dict)
    n_samples: int = 0
    notes: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "task": self.task,
            "n_samples": self.n_samples,
            "metrics": {k: round(float(v), 4) for k, v in self.metrics.items()},
            "notes": self.notes,
        }


def build_model(name: str, task: str = "regression", seed: int = 42) -> Pipeline:
    """Build a named model as a scaler + estimator pipeline."""
    if task == "regression":
        estimators: dict[str, BaseEstimator] = {
            "ridge": Ridge(alpha=1.0, random_state=seed),
            "random_forest": RandomForestRegressor(
                n_estimators=500,
                min_samples_leaf=2,
                max_features="sqrt",
                n_jobs=-1,
                random_state=seed,
            ),
            "gradient_boosting": GradientBoostingRegressor(
                n_estimators=300, learning_rate=0.05, max_depth=3, random_state=seed
            ),
            "baseline": DummyRegressor(strategy="mean"),
        }
    elif task == "classification":
        estimators = {
            "ridge": LogisticRegression(
                C=1.0, max_iter=2000, class_weight="balanced", random_state=seed
            ),
            "logistic_regression": LogisticRegression(
                C=1.0, max_iter=2000, class_weight="balanced", random_state=seed
            ),
            "random_forest": RandomForestClassifier(
                n_estimators=500,
                min_samples_leaf=2,
                max_features="sqrt",
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=seed,
            ),
            "gradient_boosting": GradientBoostingClassifier(
                n_estimators=300, learning_rate=0.05, max_depth=3, random_state=seed
            ),
            "baseline": DummyClassifier(strategy="prior", random_state=seed),
        }
    else:
        raise ValueError(f"Unknown task '{task}'. Use 'regression' or 'classification'.")

    if name not in estimators:
        raise ValueError(
            f"Unknown model '{name}' for task '{task}'. "
            f"Available: {sorted(estimators)}"
        )

    # Trees do not need scaling, but a uniform pipeline keeps the code paths
    # identical and the cost is negligible at this data size.
    return Pipeline(
        [("scaler", StandardScaler(with_mean=True, with_std=True)), ("estimator", estimators[name])]
    )


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """RMSE, MAE, R2 and Spearman rho.

    Spearman matters here: prioritisation only needs the ranking to be right,
    even when the absolute predictions are off.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    # Spearman is undefined when either input is constant (no ranking to
    # correlate), which happens with a baseline model. Report NaN rather than
    # letting SciPy warn.
    constant_input = np.ptp(y_true) == 0 or np.ptp(y_pred) == 0
    rho = (
        float("nan")
        if len(y_true) <= 2 or constant_input
        else spearmanr(y_true, y_pred).statistic
    )
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "spearman": float(rho) if rho is not None else float("nan"),
    }


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray | None = None
) -> dict[str, float]:
    """Accuracy, precision, recall, F1 and ROC-AUC where scores are available."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_score is not None and len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return metrics


def cross_validate_model(
    model: Pipeline,
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    splitter,
    groups: np.ndarray | None = None,
    task: str = "regression",
    model_name: str = "model",
) -> EvaluationResult:
    """Cross-validated out-of-fold scores, computed on the training set only."""
    X_array = np.asarray(X, dtype=float)
    y_array = np.asarray(y)

    if task == "regression":
        predictions = cross_val_predict(model, X_array, y_array, cv=splitter, groups=groups)
        metrics = regression_metrics(y_array, predictions)
    else:
        predictions = cross_val_predict(model, X_array, y_array, cv=splitter, groups=groups)
        try:
            probabilities = cross_val_predict(
                model, X_array, y_array, cv=splitter, groups=groups, method="predict_proba"
            )[:, 1]
        except (AttributeError, IndexError, ValueError):
            probabilities = None
        metrics = classification_metrics(y_array, predictions, probabilities)

    return EvaluationResult(
        model_name=model_name,
        task=task,
        metrics=metrics,
        n_samples=len(y_array),
        notes="cross-validated out-of-fold predictions",
    )


def select_best_model(
    results: list[EvaluationResult], primary_metric: str = "rmse"
) -> EvaluationResult:
    """Pick the best candidate, respecting the metric's direction."""
    scored = [r for r in results if primary_metric in r.metrics and np.isfinite(r.metrics[primary_metric])]
    if not scored:
        raise ValueError(f"No candidate reported a usable '{primary_metric}'.")
    minimise = primary_metric in MINIMISE_METRICS
    return sorted(scored, key=lambda r: r.metrics[primary_metric], reverse=not minimise)[0]


def evaluate_on_holdout(
    model: Pipeline,
    X_test: pd.DataFrame | np.ndarray,
    y_test: pd.Series | np.ndarray,
    task: str = "regression",
    model_name: str = "model",
) -> EvaluationResult:
    """Score a fitted model on the untouched hold-out set."""
    X_array = np.asarray(X_test, dtype=float)
    y_array = np.asarray(y_test)
    predictions = model.predict(X_array)

    if task == "regression":
        metrics = regression_metrics(y_array, predictions)
    else:
        try:
            scores = model.predict_proba(X_array)[:, 1]
        except (AttributeError, IndexError):
            scores = None
        metrics = classification_metrics(y_array, predictions, scores)

    return EvaluationResult(
        model_name=model_name,
        task=task,
        metrics=metrics,
        n_samples=len(y_array),
        notes="held-out test set, scored once",
    )


def feature_importances(
    model: Pipeline, feature_names: list[str], top_n: int = 25
) -> pd.DataFrame:
    """Top features by tree importance or absolute linear coefficient."""
    estimator = model.named_steps.get("estimator")
    if estimator is None:
        return pd.DataFrame(columns=["feature", "importance"])

    if hasattr(estimator, "feature_importances_"):
        values = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coefficients = np.asarray(estimator.coef_, dtype=float)
        values = np.abs(coefficients).ravel() if coefficients.ndim > 1 else np.abs(coefficients)
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    if len(values) != len(feature_names):
        LOGGER.warning(
            "Importance length %d does not match %d feature names; skipping.",
            len(values),
            len(feature_names),
        )
        return pd.DataFrame(columns=["feature", "importance"])

    return (
        pd.DataFrame({"feature": feature_names, "importance": values})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def save_model(model: Pipeline, path: str | Path, metadata: dict[str, Any] | None = None) -> Path:
    """Persist a fitted model, with its metadata written alongside as JSON."""
    import joblib

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_path)
    if metadata:
        meta_path = out_path.with_suffix(".meta.json")
        with open(meta_path, "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, default=str)
    LOGGER.info("Saved model to %s", out_path)
    return out_path


def load_model(path: str | Path) -> Pipeline:
    """Load a model saved by :func:`save_model`."""
    import joblib

    model_path = Path(path)
    if not model_path.is_file():
        raise FileNotFoundError(f"No model at {model_path}. Run the train stage first.")
    return joblib.load(model_path)
