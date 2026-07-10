"""
Data Preprocessing Module
=========================
Handles loading, cleaning, sensor selection, RUL calculation, and
normalization for the NASA C-MAPSS turbofan engine dataset.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import (
    COLUMN_NAMES,
    CONSTANT_SENSORS,
    CONSTANT_SENSORS_FD001,
    CONSTANT_SENSORS_FD001_003,
    MAX_RUL,
)
from src.logger import get_logger

logger = get_logger(__name__, "preprocessing.log")


# ─── Data Loading ────────────────────────────────────────────────────────────

def load_cmapss_data(
    data_dir: str, subset: str = "FD001"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load training, testing, and RUL data for a given C-MAPSS subset.

    Args:
        data_dir: Directory containing the C-MAPSS text files.
        subset: Dataset identifier (FD001, FD002, FD003, or FD004).

    Returns:
        Tuple of (train_df, test_df, rul_df).
    """
    logger.info("Loading C-MAPSS %s from %s", subset, data_dir)

    train = pd.read_csv(
        Path(data_dir) / f"train_{subset}.txt",
        sep=r"\s+", header=None, names=COLUMN_NAMES,
    )
    test = pd.read_csv(
        Path(data_dir) / f"test_{subset}.txt",
        sep=r"\s+", header=None, names=COLUMN_NAMES,
    )
    rul = pd.read_csv(
        Path(data_dir) / f"RUL_{subset}.txt",
        header=None, names=["rul"],
    )

    logger.info(
        "Loaded %s — Train: %d rows / %d engines, Test: %d rows / %d engines",
        subset,
        len(train), train["unit_number"].nunique(),
        len(test), test["unit_number"].nunique(),
    )
    return train, test, rul


# ─── RUL Computation ─────────────────────────────────────────────────────────

def compute_rul(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Remaining Useful Life for training data.

    For each engine, RUL = max(time_cycles) - current time_cycles.
    The RUL is capped at MAX_RUL to avoid learning from the healthy phase.

    Args:
        df: Raw training DataFrame with unit_number and time_cycles.

    Returns:
        DataFrame with added 'rul' column.
    """
    logger.info("Computing RUL (cap=%d)", MAX_RUL)
    max_cycles = df.groupby("unit_number")["time_cycles"].max()
    df = df.copy()
    df = df.merge(max_cycles.reset_index().rename(columns={"time_cycles": "max_cycles"}),
                  on="unit_number")
    df["rul"] = df["max_cycles"] - df["time_cycles"]
    df["rul"] = df["rul"].clip(upper=MAX_RUL)
    df.drop(columns=["max_cycles"], inplace=True)
    logger.info("RUL computed — range: %.1f – %.1f, mean: %.1f",
                df["rul"].min(), df["rul"].max(), df["rul"].mean())
    return df


# ─── Sensor Selection ────────────────────────────────────────────────────────

def get_sensors_to_remove(subset: str) -> list[str]:
    """
    Return the list of sensors/columns to remove for a given subset.

    Based on EDA of the C-MAPSS dataset, certain sensors show zero or near-zero
    variance and do not carry degradation signal.

    Args:
        subset: Dataset identifier (FD001, FD002, FD003, or FD004).

    Returns:
        List of column names to drop.
    """
    if subset == "FD001":
        return CONSTANT_SENSORS_FD001
    elif subset == "FD003":
        return CONSTANT_SENSORS_FD001_003
    else:
        # FD002 and FD004 have varying operating conditions — only truly
        # constant sensors are removed
        return CONSTANT_SENSORS


def select_features(df: pd.DataFrame, subset: str) -> pd.DataFrame:
    """
    Remove constant / non-informative sensors from the DataFrame.

    Args:
        df: DataFrame containing all sensors and operational settings.
        subset: Dataset identifier.

    Returns:
        DataFrame with non-informative columns dropped.
    """
    to_remove = get_sensors_to_remove(subset)
    before = len(df.columns)
    df = df.drop(columns=to_remove, errors="ignore")
    after = len(df.columns)
    logger.info(
        "Feature selection %s: removed %d columns (%s), %d remaining",
        subset, before - after, ", ".join(to_remove), after,
    )
    return df


# ─── Normalization ───────────────────────────────────────────────────────────

def fit_scalers(train_df: pd.DataFrame, feature_cols: list[str]) -> dict[str, StandardScaler]:
    """
    Fit a StandardScaler per feature column on the training data.

    Args:
        train_df: Training DataFrame.
        feature_cols: List of columns to scale.

    Returns:
        Dictionary mapping column name to fitted scaler.
    """
    logger.info("Fitting scalers for %d features", len(feature_cols))
    scalers = {}
    for col in feature_cols:
        scaler = StandardScaler()
        scaler.fit(train_df[[col]].values)
        scalers[col] = scaler
    return scalers


def apply_scalers(df: pd.DataFrame, scalers: dict[str, StandardScaler],
                  feature_cols: list[str]) -> pd.DataFrame:
    """
    Apply pre-fitted scalers to a DataFrame.

    Args:
        df: DataFrame to transform.
        scalers: Dict of fitted scalers.
        feature_cols: Columns to scale.

    Returns:
        DataFrame with scaled feature columns.
    """
    df = df.copy()
    for col in feature_cols:
        df[col] = scalers[col].transform(df[[col]].values).ravel()
    return df


# ─── Full Preprocessing Pipeline ─────────────────────────────────────────────

def preprocess(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    rul_df: pd.DataFrame,
    subset: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, StandardScaler], list[str]]:
    """
    End-to-end preprocessing pipeline for a C-MAPSS subset.

    Steps:
        1. Compute RUL on training data.
        2. Select informative sensors.
        3. Fit scalers on training data.
        4. Apply scalers to train and test data.
        5. Merge true RUL into test data.

    Args:
        train_df: Raw training DataFrame.
        test_df: Raw test DataFrame.
        rul_df: True RUL values for test engines.
        subset: Dataset identifier.

    Returns:
        Tuple of (processed_train, processed_test, scalers, feature_columns).
    """
    logger.info("=" * 60)
    logger.info("PREPROCESSING PIPELINE — %s", subset)
    logger.info("=" * 60)

    # Step 1: Compute RUL
    train_df = compute_rul(train_df)

    # Step 2: Select features
    train_df = select_features(train_df, subset)
    test_df = select_features(test_df, subset)

    # Step 3: Identify feature columns (everything except unit_number, time_cycles, rul)
    feature_cols = [c for c in train_df.columns if c not in ("unit_number", "time_cycles", "rul")]

    # Step 4: Fit and apply scalers
    scalers = fit_scalers(train_df, feature_cols)
    train_df = apply_scalers(train_df, scalers, feature_cols)
    test_df = apply_scalers(test_df, scalers, feature_cols)

    # Step 5: Add true RUL to test
    test_with_rul = test_df.copy()
    rul_list = rul_df["rul"].values
    # Sort test engines by unit_number to align with RUL file
    engine_order = sorted(test_with_rul["unit_number"].unique())
    rul_map = dict(zip(range(1, len(engine_order) + 1), rul_list))
    # The RUL file is already ordered by engine number
    rul_ordered = sorted(zip(engine_order, rul_list))
    engine_rul = dict(rul_ordered)
    test_with_rul["rul"] = test_with_rul["unit_number"].map(engine_rul)

    logger.info("Preprocessing complete — features: %s", feature_cols)
    return train_df, test_with_rul, scalers, feature_cols
