"""
Configuration file for HAL Predictive Maintenance Project.
Contains all hyperparameters, paths, and settings used across the project.
"""

import os

# ─── Paths ───────────────────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODEL_DIR = os.path.join(PROJECT_ROOT, "models")
VIZ_DIR = os.path.join(PROJECT_ROOT, "visualizations")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

# ─── Column Definitions ──────────────────────────────────────────────────────
COLUMN_NAMES = [
    "unit_number", "time_cycles",
    "op_setting_1", "op_setting_2", "op_setting_3",
    "sensor_1", "sensor_2", "sensor_3", "sensor_4", "sensor_5",
    "sensor_6", "sensor_7", "sensor_8", "sensor_9", "sensor_10",
    "sensor_11", "sensor_12", "sensor_13", "sensor_14", "sensor_15",
    "sensor_16", "sensor_17", "sensor_18", "sensor_19", "sensor_20",
    "sensor_21"
]

# Sensors to remove (constant/near-constant across all engines)
CONSTANT_SENSORS = ["sensor_1", "sensor_5", "sensor_10", "sensor_18", "sensor_19"]
# Additional constant for single-condition datasets (FD001, FD003)
CONSTANT_SENSORS_FD001_003 = CONSTANT_SENSORS + ["op_setting_1", "op_setting_2", "op_setting_3"]
# sensor_6 is near-constant only in FD001 (single condition, single fault)
CONSTANT_SENSORS_FD001 = CONSTANT_SENSORS + ["sensor_6", "op_setting_1", "op_setting_2", "op_setting_3"]

# ─── Preprocessing Parameters ────────────────────────────────────────────────
MAX_RUL = 130          # RUL cap — beyond this, engine is considered healthy
WINDOW_SIZE = 30       # Sliding window size for time-series sequences
EMA_SPAN = 10          # Exponential Moving Average span for smoothing

# ─── Model Hyperparameters ───────────────────────────────────────────────────
RANDOM_FOREST_PARAMS = {
    "n_estimators": 200,
    "max_depth": 20,
    "min_samples_split": 5,
    "min_samples_leaf": 2,
    "max_features": "sqrt",
    "random_state": 42,
    "n_jobs": -1,
}

XGBOOST_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "random_state": 42,
    "n_jobs": -1,
    "early_stopping_rounds": 20,
}

SVR_PARAMS = {
    "kernel": "rbf",
    "C": 100,
    "gamma": "scale",
    "epsilon": 0.1,
    "max_iter": 10000,
}

# ─── Evaluation ──────────────────────────────────────────────────────────────
# NASA scoring function weights
SCORE_WEIGHT_LATE = 10.0   # Penalty for late prediction (overestimation)
SCORE_WEIGHT_EARLY = 1.0   # Penalty for early prediction (underestimation)

# Risk thresholds for maintenance recommendation
RUL_CRITICAL = 15          # Critical: immediate maintenance required
RUL_WARNING = 30           # Warning: schedule maintenance soon
RUL_NORMAL = 50            # Normal: routine monitoring
