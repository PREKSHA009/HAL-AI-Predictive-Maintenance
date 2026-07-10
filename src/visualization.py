"""
Visualization Module
=====================
Generates comprehensive EDA plots, feature importance charts,
prediction comparisons, and SHAP-style explanations.
"""

import logging
import os

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.logger import get_logger

logger = get_logger(__name__, "visualization.log")

# ─── Style ───────────────────────────────────────────────────────────────────
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
})


def save_figure(fig, path: str) -> str:
    """Save a matplotlib figure and close it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    logger.info("Saved figure: %s", path)
    return path


# ─── Dataset Overview ────────────────────────────────────────────────────────

def plot_dataset_overview(train_df: pd.DataFrame, test_df: pd.DataFrame,
                          subset: str, save_dir: str) -> list[str]:
    """
    Generate overview plots for a C-MAPSS subset.

    Returns list of saved figure paths.
    """
    paths = []

    # 1. Engine lifecycle distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, df, title in zip(
        axes, [train_df, test_df],
        ["Train Engines", "Test Engines"],
    ):
        lifecycle = df.groupby("unit_number")["time_cycles"].max()
        ax.hist(lifecycle, bins=30, color="#1f77b4", alpha=0.85, edgecolor="white")
        ax.set_title(title)
        ax.set_xlabel("Total Cycles (Lifespan)")
        ax.set_ylabel("Number of Engines")
        ax.axvline(lifecycle.median(), color="red", linestyle="--", label=f"Median: {lifecycle.median():.0f}")
        ax.legend()
    fig.suptitle(f"Engine Lifecycle Distribution — {subset}", fontsize=16, fontweight="bold")
    paths.append(save_figure(fig, os.path.join(save_dir, f"{subset}_lifecycle_distribution.png")))

    # 2. RUL distribution
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    if "rul" in train_df.columns:
        axes[0].hist(train_df["rul"], bins=40, color="#2ca02c", alpha=0.85, edgecolor="white")
        axes[0].set_title("Training RUL Distribution")
        axes[0].set_xlabel("Remaining Useful Life (cycles)")
        axes[0].axvline(train_df["rul"].median(), color="red", linestyle="--",
                        label=f"Median: {train_df['rul'].median():.0f}")
        axes[0].legend()
    if "rul" in test_df.columns:
        axes[1].hist(test_df["rul"], bins=40, color="#ff7f0e", alpha=0.85, edgecolor="white")
        axes[1].set_title("Test RUL Distribution")
        axes[1].set_xlabel("Remaining Useful Life (cycles)")
        axes[1].axvline(test_df["rul"].median(), color="red", linestyle="--",
                        label=f"Median: {test_df['rul'].median():.0f}")
        axes[1].legend()
    fig.suptitle(f"RUL Distribution — {subset}", fontsize=16, fontweight="bold")
    paths.append(save_figure(fig, os.path.join(save_dir, f"{subset}_rul_distribution.png")))

    return paths


# ─── Sensor Degradation Trends ───────────────────────────────────────────────

def plot_sensor_trends(train_df: pd.DataFrame, sensor_cols: list[str],
                       subset: str, save_dir: str, n_sensors: int = 8) -> list[str]:
    """
    Plot degradation trends for selected sensors over engine lifecycle.

    Args:
        train_df: Preprocessed training data.
        sensor_cols: Original sensor column names (before engineering).
        subset: Dataset identifier.
        save_dir: Output directory.
        n_sensors: Number of sensors to plot.

    Returns:
        List of saved figure paths.
    """
    paths = []

    # Select sensors with highest variance (most informative)
    sensor_std = {c: train_df[c].std() for c in sensor_cols if c in train_df.columns}
    top_sensors = sorted(sensor_std, key=sensor_std.get, reverse=True)[:n_sensors]

    fig, axes = plt.subplots(len(top_sensors), 1, figsize=(14, 4 * len(top_sensors)))
    if len(top_sensors) == 1:
        axes = [axes]

    for i, sensor in enumerate(top_sensors):
        # Plot first 5 engines as representative samples
        engines = train_df["unit_number"].unique()[:5]
        for eng in engines:
            eng_data = train_df[train_df["unit_number"] == eng].sort_values("time_cycles")
            axes[i].plot(eng_data["time_cycles"], eng_data[sensor],
                         linewidth=0.8, alpha=0.7, label=f"Engine {int(eng)}")
        axes[i].set_title(sensor, fontsize=12)
        axes[i].set_xlabel("Time Cycles")
        axes[i].legend(loc="best", fontsize=8)

    fig.suptitle(f"Sensor Degradation Trends — {subset} (Top {n_sensors} Sensors)",
                 fontsize=16, fontweight="bold", y=0.995)
    plt.tight_layout()
    paths.append(save_figure(fig, os.path.join(save_dir, f"{subset}_sensor_trends.png")))

    return paths


# ─── Correlation Heatmap ────────────────────────────────────────────────────

def plot_correlation_heatmap(df: pd.DataFrame, feature_cols: list[str],
                             subset: str, save_dir: str) -> list[str]:
    """
    Generate correlation heatmap for all features.

    Args:
        df: DataFrame with features.
        feature_cols: Columns to include in heatmap.
        subset: Dataset identifier.
        save_dir: Output directory.

    Returns:
        List of saved figure paths.
    """
    paths = []

    # Use subset of features to keep heatmap readable
    sensor_cols = [c for c in feature_cols if c.startswith("sensor") and not c.endswith(("ema", "rmean", "rstd", "delta"))]

    fig, ax = plt.subplots(figsize=(14, 12))
    corr = df[sensor_cols].corr()
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                ax=ax, xticklabels=True, yticklabels=True,
                cbar_kws={"shrink": 0.8})
    ax.set_title(f"Sensor Correlation Heatmap — {subset}", fontsize=16, fontweight="bold")
    plt.tight_layout()
    paths.append(save_figure(fig, os.path.join(save_dir, f"{subset}_correlation_heatmap.png")))

    return paths


# ─── Model Comparison ────────────────────────────────────────────────────────

def plot_model_comparison(all_metrics: dict[str, dict[str, float]],
                          subset: str, save_dir: str) -> list[str]:
    """
    Generate bar charts comparing model performance.

    Args:
        all_metrics: Dict mapping model name to evaluation metrics.
        subset: Dataset identifier.
        save_dir: Output directory.

    Returns:
        List of saved figure paths.
    """
    paths = []

    models = list(all_metrics.keys())
    rmse_vals = [all_metrics[m]["RMSE"] for m in models]
    mae_vals = [all_metrics[m]["MAE"] for m in models]
    r2_vals = [all_metrics[m]["R2"] for m in models]
    score_vals = [all_metrics[m]["NASA_Score"] for m in models]

    colors = ["#2ca02c", "#ff7f0e", "#1f77b4"]

    # RMSE comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(models, rmse_vals, color=colors[:len(models)], alpha=0.85, edgecolor="white")
    ax.set_title(f"RMSE Comparison — {subset}", fontsize=16, fontweight="bold")
    ax.set_ylabel("RMSE (cycles)")
    for bar, val in zip(bars, rmse_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.2f}", ha="center", va="bottom", fontweight="bold")
    plt.tight_layout()
    paths.append(save_figure(fig, os.path.join(save_dir, f"{subset}_rmse_comparison.png")))

    # MAE comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(models, mae_vals, color=colors[:len(models)], alpha=0.85, edgecolor="white")
    ax.set_title(f"MAE Comparison — {subset}", fontsize=16, fontweight="bold")
    ax.set_ylabel("MAE (cycles)")
    for bar, val in zip(bars, mae_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{val:.2f}", ha="center", va="bottom", fontweight="bold")
    plt.tight_layout()
    paths.append(save_figure(fig, os.path.join(save_dir, f"{subset}_mae_comparison.png")))

    # NASA Score comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(models, score_vals, color=colors[:len(models)], alpha=0.85, edgecolor="white")
    ax.set_title(f"NASA Score Comparison — {subset} (Lower is Better)", fontsize=16, fontweight="bold")
    ax.set_ylabel("NASA Score")
    for bar, val in zip(bars, score_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                f"{val:.0f}", ha="center", va="bottom", fontweight="bold")
    plt.tight_layout()
    paths.append(save_figure(fig, os.path.join(save_dir, f"{subset}_score_comparison.png")))

    return paths


# ─── Prediction vs Actual ────────────────────────────────────────────────────

def plot_predictions(y_true: np.ndarray, y_pred: np.ndarray, model_name: str,
                     subset: str, save_dir: str) -> list[str]:
    """
    Generate scatter plot of predicted vs actual RUL.

    Args:
        y_true: Ground-truth RUL values.
        y_pred: Predicted RUL values.
        model_name: Name of the model.
        subset: Dataset identifier.
        save_dir: Output directory.

    Returns:
        List of saved figure paths.
    """
    paths = []

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(y_true, y_pred, alpha=0.5, s=20, color="#1f77b4")
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([0, max_val], [0, max_val], "r--", linewidth=2, label="Perfect Prediction")

    # Add ±13 and ±20 cycle bands
    ax.fill_between([0, max_val], [0, 0], [max_val * 0.2, max_val * 0.2],
                    alpha=0.1, color="green", label="±20% band")

    ax.set_title(f"Predicted vs Actual RUL — {model_name} ({subset})",
                 fontsize=16, fontweight="bold")
    ax.set_xlabel("Actual RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.legend()
    ax.set_xlim(0, max_val)
    ax.set_ylim(0, max_val)
    plt.tight_layout()
    paths.append(save_figure(fig, os.path.join(save_dir, f"{subset}_{model_name.replace(' ', '_')}_predictions.png")))

    return paths


# ─── Feature Importance ──────────────────────────────────────────────────────

def plot_feature_importance(model, feature_names: list[str],
                            subset: str, model_name: str, save_dir: str) -> list[str]:
    """
    Plot feature importance for a trained model.

    Args:
        model: Trained model with feature_importances_ or coef_ attribute.
        feature_names: List of feature column names.
        subset: Dataset identifier.
        model_name: Name of the model for labeling.
        save_dir: Output directory.

    Returns:
        List of saved figure paths.
    """
    paths = []

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
        # Handle multi-output or multi-class SVR
        if importances.ndim > 1:
            importances = np.mean(importances, axis=0)
    else:
        logger.warning("Model %s has no feature_importances_ attribute", model_name)
        return paths

    # Handle size mismatch — importances may be shorter than feature_names
    n_features = min(len(importances), len(feature_names))
    if len(importances) < len(feature_names):
        feature_names = feature_names[:len(importances)]
        logger.warning(
            "Feature importances (%d) < feature names (%d) — using first %d names",
            len(importances), len(feature_names), len(importances),
        )

    # Take top 15 features
    top_n = min(15, n_features)
    indices = np.argsort(importances)[-top_n:]
    labels = [feature_names[i] for i in indices]
    values = importances[indices]

    fig, ax = plt.subplots(figsize=(12, 8))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, top_n))
    ax.barh(range(top_n), values, color=colors, edgecolor="white")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(labels)
    ax.set_title(f"Feature Importance — {model_name} ({subset})",
                 fontsize=16, fontweight="bold")
    ax.set_xlabel("Importance")
    ax.invert_yaxis()
    plt.tight_layout()
    paths.append(save_figure(fig, os.path.join(save_dir, f"{subset}_{model_name.replace(' ', '_')}_feature_importance.png")))

    return paths
