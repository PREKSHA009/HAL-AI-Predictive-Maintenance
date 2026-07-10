#!/usr/bin/env python3
"""
HAL Predictive Maintenance — Training Pipeline
================================================
End-to-end pipeline that:
1. Loads a C-MAPSS subset
2. Preprocesses and engineers features
3. Trains RF, XGBoost, and SVR models
4. Evaluates using sliding-window approach for both train and test
5. Saves models and generates visualizations
6. Generates an EDA report

Usage:
    python train_pipeline.py FD001
    python train_pipeline.py FD002
    python train_pipeline.py FD003
    python train_pipeline.py FD004
"""

import logging
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# ─── Setup ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.config import DATA_DIR, MODEL_DIR, VIZ_DIR, WINDOW_SIZE
from src.feature_engineering import engineer_features, get_all_feature_columns
from src.logger import get_logger
from src.models import (
    compare_models, evaluate_model, save_model,
    train_random_forest, train_svr, train_xgboost,
)
from src.preprocessing import load_cmapss_data, preprocess
from src.visualization import (
    plot_correlation_heatmap, plot_dataset_overview,
    plot_feature_importance, plot_model_comparison,
    plot_predictions, plot_sensor_trends,
)

logger = get_logger(__name__, "pipeline.log")


def create_windowed_data(df: pd.DataFrame, feature_cols: list[str],
                         window_size: int = WINDOW_SIZE,
                         is_test: bool = False, rul_df: pd.DataFrame = None
                         ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create sliding-window feature matrices for training or testing.

    For training: every valid window is a sample.
    For testing: only the LAST window of each engine is used.

    Args:
        df: Preprocessed DataFrame with features and RUL.
        feature_cols: List of feature column names.
        window_size: Sliding window size.
        is_test: Whether this is test data (only last window per engine).
        rul_df: True RUL DataFrame (only used if df doesn't have 'rul').

    Returns:
        Tuple of (X, y, unit_numbers) — feature matrix, targets, engine IDs.
    """
    X_list, y_list, id_list = [], [], []

    for unit_id, eng_df in df.groupby("unit_number"):
        eng_df = eng_df.sort_values("time_cycles").reset_index(drop=True)
        n = len(eng_df)

        if is_test:
            # Use only the last window
            start = max(0, n - window_size)
            window_data = eng_df[feature_cols].values[start:]
            # Pad if engine has fewer cycles than window_size
            if len(window_data) < window_size:
                pad = np.zeros((window_size - len(window_data), len(feature_cols)))
                window_data = np.vstack([pad, window_data])
            X_list.append(window_data.flatten())
            # True RUL for this engine
            if "rul" in eng_df.columns:
                y_list.append(eng_df["rul"].iloc[-1])
            else:
                # Look up from rul_df
                idx = eng_df.index[-1]
                y_list.append(rul_df.loc[eng_df.index, "rul"].iloc[0]
                              if eng_df.index.isin(rul_df.index) else 0)
            id_list.append(unit_id)
        else:
            # All valid windows
            for i in range(window_size, n):
                window_data = eng_df[feature_cols].values[i - window_size:i]
                X_list.append(window_data.flatten())
                y_list.append(eng_df["rul"].iloc[i])
                id_list.append(unit_id)

    X = np.array(X_list)
    y = np.array(y_list)
    ids = np.array(id_list)
    return X, y, ids


def run_pipeline(subset: str):
    """Run the full training pipeline for a given C-MAPSS subset."""
    start_time = time.time()

    logger.info("=" * 70)
    logger.info("HAL PREDICTIVE MAINTENANCE — TRAINING PIPELINE")
    logger.info("Subset: %s", subset)
    logger.info("=" * 70)

    # ── Sub-dirs ──────────────────────────────────────────────────────────
    subset_model_dir = os.path.join(MODEL_DIR, subset)
    subset_viz_dir = os.path.join(VIZ_DIR, subset)
    os.makedirs(subset_model_dir, exist_ok=True)
    os.makedirs(subset_viz_dir, exist_ok=True)

    # ── 1. Load Data ──────────────────────────────────────────────────────
    logger.info("STEP 1: Loading data...")
    train_df, test_df, rul_df = load_cmapss_data(DATA_DIR, subset)

    # ── 2. Preprocessing ──────────────────────────────────────────────────
    logger.info("STEP 2: Preprocessing...")
    train_proc, test_proc, scalers, feature_cols = preprocess(
        train_df, test_df, rul_df, subset,
    )

    # ── 3. Feature Engineering ────────────────────────────────────────────
    logger.info("STEP 3: Feature engineering...")
    sensor_cols = [c for c in feature_cols]  # feature_cols already excludes rul
    train_eng = engineer_features(train_proc, sensor_cols)
    test_eng = engineer_features(test_proc, sensor_cols)

    all_feature_cols = get_all_feature_columns(feature_cols)
    all_feature_cols = [c for c in all_feature_cols if c in train_eng.columns]

    logger.info("Total features after engineering: %d", len(all_feature_cols))

    # ── 4. EDA Visualizations ─────────────────────────────────────────────
    logger.info("STEP 4: Generating EDA visualizations...")
    plot_dataset_overview(train_proc, test_proc, subset, subset_viz_dir)
    plot_sensor_trends(train_proc, feature_cols, subset, subset_viz_dir)
    plot_correlation_heatmap(train_proc, feature_cols, subset, subset_viz_dir)

    # ── 5. Prepare Data with Sliding Windows ──────────────────────────────
    logger.info("STEP 5: Creating windowed training data...")
    X_all, y_all, ids_all = create_windowed_data(train_eng, all_feature_cols, WINDOW_SIZE)
    logger.info("Windowed samples: %d", len(X_all))

    # Split by engine IDs to prevent leakage
    unique_ids = np.unique(ids_all)
    train_ids, val_ids = train_test_split(unique_ids, test_size=0.2, random_state=42)

    X_train = X_all[np.isin(ids_all, train_ids)]
    y_train = y_all[np.isin(ids_all, train_ids)]
    X_val = X_all[np.isin(ids_all, val_ids)]
    y_val = y_all[np.isin(ids_all, val_ids)]
    logger.info("Train: %d samples, Validation: %d samples", len(X_train), len(X_val))

    # ── 6. Train Models ───────────────────────────────────────────────────
    logger.info("STEP 6: Training models...")
    all_metrics = {}
    trained_models = {}

    # Random Forest
    logger.info("--- Random Forest ---")
    rf_model, rf_metrics = train_random_forest(X_train, y_train, X_val, y_val)
    trained_models["Random Forest"] = rf_model
    all_metrics["Random Forest"] = rf_metrics

    # XGBoost
    logger.info("--- XGBoost ---")
    xgb_model, xgb_metrics = train_xgboost(X_train, y_train, X_val, y_val)
    trained_models["XGBoost"] = xgb_model
    all_metrics["XGBoost"] = xgb_metrics

    # SVR (subsample for speed)
    logger.info("--- SVR ---")
    max_svr_samples = min(20000, len(X_train))
    idx = np.random.RandomState(42).choice(len(X_train), max_svr_samples, replace=False)
    svr_model, svr_metrics = train_svr(
        X_train[idx], y_train[idx], X_val, y_val,
    )
    trained_models["SVR"] = svr_model
    all_metrics["SVR"] = svr_metrics

    # ── 7. Compare Models ─────────────────────────────────────────────────
    logger.info("STEP 7: Comparing models...")
    best_model_name = compare_models(all_metrics)
    plot_model_comparison(all_metrics, subset, subset_viz_dir)

    # ── 8. Final Evaluation on Test Set ───────────────────────────────────
    logger.info("STEP 8: Final evaluation on test set (sliding window)...")
    X_test, y_test, test_ids = create_windowed_data(
        test_eng, all_feature_cols, WINDOW_SIZE, is_test=True
    )
    logger.info("Test samples: %d", len(X_test))

    final_results = {}
    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        metrics = evaluate_model(y_test, y_pred, name)
        final_results[name] = metrics
        plot_predictions(y_test, y_pred, name, subset, subset_viz_dir)
        plot_feature_importance(model, all_feature_cols, subset, name, subset_viz_dir)

    # ── 9. Save Models ────────────────────────────────────────────────────
    logger.info("STEP 9: Saving models...")
    best_model = trained_models[best_model_name]
    model_path = save_model(best_model, f"best_model_{subset}", subset_model_dir)

    for name, model in trained_models.items():
        save_model(model, f"{name.replace(' ', '_').lower()}_{subset}", subset_model_dir)

    # Save scalers
    scaler_path = os.path.join(subset_model_dir, f"scalers_{subset}.joblib")
    joblib.dump(scalers, scaler_path)
    logger.info("Scalers saved: %s", scaler_path)

    # Save feature columns
    feat_path = os.path.join(subset_model_dir, f"feature_columns_{subset}.txt")
    with open(feat_path, "w") as f:
        f.write("\n".join(all_feature_cols))
    logger.info("Feature columns saved: %s", feat_path)

    # ── 10. Summary Report ────────────────────────────────────────────────
    logger.info("STEP 10: Generating summary report...")
    total_time = time.time() - start_time

    report_lines = [
        f"HAL PREDICTIVE MAINTENANCE — TRAINING REPORT",
        f"{'=' * 60}",
        f"Subset: {subset}",
        f"Total time: {total_time:.1f} seconds",
        f"",
        f"DATASET:",
        f"  Train engines: {train_df['unit_number'].nunique()}",
        f"  Test engines: {test_df['unit_number'].nunique()}",
        f"  Train rows: {len(train_df)}",
        f"  Test rows: {len(test_df)}",
        f"  Windowed train samples: {len(X_all)}",
        f"  Windowed test samples: {len(X_test)}",
        f"  Features (after engineering): {len(all_feature_cols)}",
        f"",
        f"MODEL COMPARISON (Validation):",
    ]
    for name, metrics in all_metrics.items():
        report_lines.append(
            f"  {name}: RMSE={metrics['RMSE']:.2f}, MAE={metrics['MAE']:.2f}, "
            f"R²={metrics['R2']:.4f}, Score={metrics['NASA_Score']:.0f}"
        )
    report_lines.extend([f"", f"TEST SET RESULTS:"])
    for name, metrics in final_results.items():
        report_lines.append(
            f"  {name}: RMSE={metrics['RMSE']:.2f}, MAE={metrics['MAE']:.2f}, "
            f"R²={metrics['R2']:.4f}, Score={metrics['NASA_Score']:.0f}"
        )
    report_lines.extend([f"", f"BEST MODEL: {best_model_name}", ""])

    report_text = "\n".join(report_lines)
    report_path = os.path.join(subset_viz_dir, "training_report.txt")
    with open(report_path, "w") as f:
        f.write(report_text)
    logger.info("Report saved: %s", report_path)

    print("\n" + report_text)

    return trained_models, final_results, best_model_name


# ─── Main ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    subset = sys.argv[1] if len(sys.argv) > 1 else "FD001"
    valid_subsets = ["FD001", "FD002", "FD003", "FD004"]
    if subset not in valid_subsets:
        print(f"Invalid subset '{subset}'. Choose from: {valid_subsets}")
        sys.exit(1)

    trained_models, final_results, best_model = run_pipeline(subset)
    print(f"\nPipeline complete. Best model: {best_model}")
