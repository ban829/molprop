"""Figures for exploratory analysis and model evaluation.

All figures are written to the configured figures directory at 300 dpi with
axis labels and units, so they can go straight into a report. Plotting never
raises: a figure that cannot be drawn logs a warning and returns ``None``,
because a missing plot should not stop a pipeline run.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: no display needed on a server
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

FIGURE_DPI = 300
PALETTE = {
    "primary": "#2A6F97",
    "secondary": "#E09F3E",
    "neutral": "#6C757D",
    "accent": "#9E2A2B",
}


def _save(fig: plt.Figure, path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=FIGURE_DPI, bbox_inches="tight")
    plt.close(fig)
    LOGGER.info("Wrote figure %s", out_path)
    return out_path


def plot_label_distribution(
    frame: pd.DataFrame, output_path: str | Path, label_column: str = "p_activity"
) -> Path | None:
    """Histogram of the activity label, with the potency scale annotated."""
    try:
        values = pd.to_numeric(frame[label_column], errors="coerce").dropna()
        if values.empty:
            return None

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.hist(values, bins=30, color=PALETTE["primary"], edgecolor="white", alpha=0.9)
        median = float(values.median())
        ax.axvline(
            median,
            color=PALETTE["accent"],
            linestyle="--",
            linewidth=1.5,
            label=f"median = {median:.2f}",
        )
        ax.set_xlabel("pActivity  (-log₁₀ molar;  6 = 1 µM,  9 = 1 nM)")
        ax.set_ylabel("Compounds")
        ax.set_title(f"Activity distribution (n = {len(values):,})")
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        return _save(fig, output_path)
    except Exception as error:  # noqa: BLE001
        LOGGER.warning("Could not plot label distribution: %s", error)
        return None


def plot_descriptor_panel(
    frame: pd.DataFrame,
    output_path: str | Path,
    descriptors: tuple[str, ...] = ("mol_weight", "clogp", "tpsa", "qed"),
) -> Path | None:
    """Small-multiples histograms of the key physicochemical descriptors."""
    try:
        available = [d for d in descriptors if d in frame.columns]
        if not available:
            return None

        n = len(available)
        fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.2))
        axes = np.atleast_1d(axes)
        labels = {
            "mol_weight": "Molecular weight (Da)",
            "clogp": "cLogP",
            "tpsa": "TPSA (Å²)",
            "qed": "QED (0–1)",
        }
        for ax, name in zip(axes, available):
            values = pd.to_numeric(frame[name], errors="coerce").dropna()
            ax.hist(values, bins=25, color=PALETTE["primary"], edgecolor="white", alpha=0.9)
            ax.set_xlabel(labels.get(name, name))
            ax.set_ylabel("Compounds" if ax is axes[0] else "")
            ax.spines[["top", "right"]].set_visible(False)
        fig.suptitle("Physicochemical property distributions", y=1.03)
        return _save(fig, output_path)
    except Exception as error:  # noqa: BLE001
        LOGGER.warning("Could not plot descriptor panel: %s", error)
        return None


def plot_predicted_vs_observed(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: str | Path,
    title: str = "Held-out predictions",
    metrics: dict[str, float] | None = None,
) -> Path | None:
    """Scatter of predicted against observed, with the identity line."""
    try:
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)
        mask = np.isfinite(y_true) & np.isfinite(y_pred)
        y_true, y_pred = y_true[mask], y_pred[mask]
        if y_true.size == 0:
            return None

        fig, ax = plt.subplots(figsize=(5.2, 5))
        ax.scatter(
            y_true, y_pred, s=26, alpha=0.65, color=PALETTE["primary"], edgecolor="none"
        )
        low = float(min(y_true.min(), y_pred.min())) - 0.3
        high = float(max(y_true.max(), y_pred.max())) + 0.3
        ax.plot([low, high], [low, high], color=PALETTE["neutral"], linestyle="--", linewidth=1)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_xlabel("Observed pActivity")
        ax.set_ylabel("Predicted pActivity")
        ax.set_title(title)
        ax.set_aspect("equal", adjustable="box")

        if metrics:
            text = "\n".join(
                f"{key.upper()} = {value:.3f}"
                for key, value in metrics.items()
                if np.isfinite(value)
            )
            ax.text(
                0.03,
                0.97,
                text,
                transform=ax.transAxes,
                va="top",
                ha="left",
                fontsize=9,
                bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "alpha": 0.8, "edgecolor": "#DDD"},
            )
        ax.spines[["top", "right"]].set_visible(False)
        return _save(fig, output_path)
    except Exception as error:  # noqa: BLE001
        LOGGER.warning("Could not plot predicted vs observed: %s", error)
        return None


def plot_feature_importances(
    importances: pd.DataFrame, output_path: str | Path, top_n: int = 20
) -> Path | None:
    """Horizontal bar chart of the most important features."""
    try:
        if importances.empty:
            return None
        top = importances.head(top_n).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6.5, max(3.0, 0.3 * len(top))))
        ax.barh(top["feature"], top["importance"], color=PALETTE["secondary"], alpha=0.9)
        ax.set_xlabel("Relative importance")
        ax.set_title(f"Top {len(top)} features")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=8)
        return _save(fig, output_path)
    except Exception as error:  # noqa: BLE001
        LOGGER.warning("Could not plot feature importances: %s", error)
        return None


def plot_model_comparison(
    results: pd.DataFrame, output_path: str | Path, metric: str = "rmse"
) -> Path | None:
    """Bar chart comparing cross-validated candidate models."""
    try:
        if results.empty or metric not in results.columns:
            return None
        ordered = results.sort_values(metric, ascending=metric in {"rmse", "mae"})
        fig, ax = plt.subplots(figsize=(6, 3.6))
        ax.bar(ordered["model_name"], ordered[metric], color=PALETTE["primary"], alpha=0.9)
        ax.set_ylabel(metric.upper())
        ax.set_xlabel("")
        ax.set_title(f"Cross-validated {metric.upper()} by model")
        ax.spines[["top", "right"]].set_visible(False)
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
        return _save(fig, output_path)
    except Exception as error:  # noqa: BLE001
        LOGGER.warning("Could not plot model comparison: %s", error)
        return None
