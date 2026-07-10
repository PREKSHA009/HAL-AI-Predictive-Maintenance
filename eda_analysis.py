#!/usr/bin/env python3
"""
HAL Predictive Maintenance — EDA Analysis Script
==================================================
Generates comprehensive exploratory data analysis plots
for all four C-MAPSS subsets.

Usage:
    python eda_analysis.py          # All subsets
    python eda_analysis.py FD001    # Specific subset
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.config import COLUMN_NAMES, DATA_DIR, VIZ_DIR
from src.logger import get_logger
from src.preprocessing import compute_rul, get_sensors_to_remove, load_cmapss_data, select_features
from src.visualization import (
    plot_correlation_heatmap, plot_dataset_overview,
    plot_sensor_trends,
)

logger = get_logger(__name__, "eda.log")


def run_eda(subset: str):
    """Run EDA for a single C-MAPSS subset."""
    logger.info("=" * 60)
    logger.info("EDA — %s", subset)
    logger.info("=" * 60)

    subset_viz_dir = os.path.join(VIZ_DIR, subset)
    os.makedirs(subset_viz_dir, exist_ok=True)

    # Load
    train_df, test_df, rul_df = load_cmapss_data(DATA_DIR, subset)

    # Compute RUL
    train_df = compute_rul(train_df)

    # Select features
    train_df = select_features(train_df, subset)
    test_df = select_features(test_df, subset)

    feature_cols = [c for c in train_df.columns if c not in ("unit_number", "time_cycles")]

    # Sensor cols for visualization
    sensor_cols = [c for c in feature_cols if c not in ("rul",)]

    # Generate plots
    plot_dataset_overview(train_df, test_df, subset, subset_viz_dir)
    plot_sensor_trends(train_df, sensor_cols, subset, subset_viz_dir)
    plot_correlation_heatmap(train_df, feature_cols, subset, subset_viz_dir)

    logger.info("EDA complete for %s — plots saved to %s", subset, subset_viz_dir)
    return subset_viz_dir


if __name__ == "__main__":
    subset = sys.argv[1] if len(sys.argv) > 1 else "ALL"

    if subset == "ALL":
        for s in ["FD001", "FD002", "FD003", "FD004"]:
            run_eda(s)
        print("\nEDA complete for all subsets. Visualizations saved to:", VIZ_DIR)
    else:
        run_eda(subset)
        print(f"\nEDA complete for {subset}. Visualizations saved to:", VIZ_DIR)
