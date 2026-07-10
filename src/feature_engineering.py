"""
Feature Engineering Module
===========================
Generates windowed time-series features, exponential moving averages,
and statistical aggregates for the C-MAPSS dataset.
"""

import logging

import numpy as np
import pandas as pd

from src.config import EMA_SPAN, WINDOW_SIZE
from src.logger import get_logger

logger = get_logger(__name__, "feature_engineering.log")


# ─── Exponential Moving Average ──────────────────────────────────────────────

def add_ema_features(df: pd.DataFrame, sensor_cols: list[str],
                     span: int = EMA_SPAN) -> pd.DataFrame:
    """
    Add Exponential Moving Average features for each sensor.

    EMA smooths sensor noise and highlights degradation trends.

    Args:
        df: DataFrame with sensor columns.
        sensor_cols: List of sensor column names.
        span: EMA span (higher = more smoothing).

    Returns:
        DataFrame with added EMA columns.
    """
    df = df.copy()
    for col in sensor_cols:
        ema_col = f"{col}_ema"
        df[ema_col] = df.groupby("unit_number")[col].transform(
            lambda x: x.ewm(span=span, adjust=False).mean()
        )
    logger.info("Added %d EMA features (span=%d)", len(sensor_cols), span)
    return df


# ─── Rolling Statistics ──────────────────────────────────────────────────────

def add_rolling_features(df: pd.DataFrame, sensor_cols: list[str],
                         window: int = WINDOW_SIZE) -> pd.DataFrame:
    """
    Add rolling mean and rolling std features for each sensor.

    These capture local degradation trends and variability.

    Args:
        df: DataFrame with sensor columns.
        sensor_cols: List of sensor column names.
        window: Rolling window size.

    Returns:
        DataFrame with added rolling feature columns.
    """
    df = df.copy()
    for col in sensor_cols:
        df[f"{col}_rmean"] = df.groupby("unit_number")[col].transform(
            lambda x: x.rolling(window, min_periods=1).mean()
        )
        df[f"{col}_rstd"] = df.groupby("unit_number")[col].transform(
            lambda x: x.rolling(window, min_periods=1).std().fillna(0)
        )
    logger.info("Added %d rolling mean + %d rolling std features (window=%d)",
                len(sensor_cols), len(sensor_cols), window)
    return df


# ─── Delta (Rate of Change) ─────────────────────────────────────────────────

def add_delta_features(df: pd.DataFrame, sensor_cols: list[str]) -> pd.DataFrame:
    """
    Add first-order difference (delta) features for each sensor.

    Delta captures the rate of degradation and is a strong predictor.

    Args:
        df: DataFrame with sensor columns.
        sensor_cols: List of sensor column names.

    Returns:
        DataFrame with added delta columns.
    """
    df = df.copy()
    for col in sensor_cols:
        df[f"{col}_delta"] = df.groupby("unit_number")[col].transform(
            lambda x: x.diff().fillna(0)
        )
    logger.info("Added %d delta features", len(sensor_cols))
    return df


# ─── Full Feature Engineering Pipeline ───────────────────────────────────────

def engineer_features(df: pd.DataFrame, sensor_cols: list[str],
                      add_ema: bool = True,
                      add_rolling: bool = True,
                      add_delta: bool = True) -> pd.DataFrame:
    """
    Apply all feature engineering transformations.

    Args:
        df: DataFrame with sensor columns.
        sensor_cols: Original sensor column names.
        add_ema: Whether to add EMA features.
        add_rolling: Whether to add rolling features.
        add_delta: Whether to add delta features.

    Returns:
        DataFrame with engineered features.
    """
    logger.info("=" * 60)
    logger.info("FEATURE ENGINEERING — %d base sensors → ", len(sensor_cols))

    df = df.copy()

    if add_ema:
        df = add_ema_features(df, sensor_cols)
    if add_rolling:
        df = add_rolling_features(df, sensor_cols)
    if add_delta:
        df = add_delta_features(df, sensor_cols)

    logger.info("Final feature count: %d", len(df.columns))
    return df


def get_all_feature_columns(original_cols: list[str]) -> list[str]:
    """
    Return the full list of feature column names after engineering.

    Args:
        original_cols: Original sensor / operational setting columns.

    Returns:
        List of all feature column names (original + EMA + rolling + delta).
    """
    features = list(original_cols)
    for col in original_cols:
        features.append(f"{col}_ema")
        features.append(f"{col}_rmean")
        features.append(f"{col}_rstd")
        features.append(f"{col}_delta")
    return features
