"""
Model Training Module
======================
Implements training, evaluation, and saving for multiple ML regressors:
Random Forest, XGBoost, and Support Vector Regression.
"""

import logging
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from xgboost import XGBRegressor

from src.config import RANDOM_FOREST_PARAMS, SVR_PARAMS, XGBOOST_PARAMS
from src.logger import get_logger

logger = get_logger(__name__, "models.log")


# ─── NASA Scoring Function ───────────────────────────────────────────────────

def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Compute the NASA PHM08 scoring function.

    Late predictions (overestimation) are penalized 10x more heavily than
    early predictions (underestimation), reflecting the higher safety risk
    of deploying a degraded engine.

    Args:
        y_true: Ground-truth RUL values.
        y_pred: Predicted RUL values.

    Returns:
        Aggregate score (lower is better).
    """
    errors = y_pred - y_true
    score = 0.0
    for e in errors:
        if e < 0:
            # Early prediction — less severe penalty
            score += np.exp(-e / 13.0) - 1.0
        else:
            # Late prediction — severe penalty
            score += np.exp(e / 10.0) - 1.0
    return score


# ─── Evaluation Metrics ──────────────────────────────────────────────────────

def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray,
                   model_name: str = "") -> dict[str, float]:
    """
    Compute a comprehensive set of regression evaluation metrics.

    Args:
        y_true: Ground-truth RUL values.
        y_pred: Predicted RUL values.
        model_name: Optional model name for logging.

    Returns:
        Dictionary with RMSE, MAE, R², and NASA Score.
    """
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    score = nasa_score(y_true, y_pred)

    metrics = {
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2,
        "NASA_Score": score,
    }

    logger.info(
        "%s Evaluation — RMSE: %.2f | MAE: %.2f | R²: %.4f | Score: %.2f",
        model_name, rmse, mae, r2, score,
    )
    return metrics


# ─── Model Trainers ──────────────────────────────────────────────────────────

def train_random_forest(X_train: np.ndarray, y_train: np.ndarray,
                        X_val: np.ndarray = None, y_val: np.ndarray = None
                        ) -> tuple[RandomForestRegressor, dict]:
    """
    Train a Random Forest Regressor.

    Args:
        X_train: Training feature matrix.
        y_train: Training RUL targets.
        X_val: Validation feature matrix (optional).
        y_val: Validation targets (optional).

    Returns:
        Tuple of (fitted model, evaluation metrics dict).
    """
    logger.info("Training Random Forest (n_estimators=%d, max_depth=%d)",
                RANDOM_FOREST_PARAMS["n_estimators"],
                RANDOM_FOREST_PARAMS["max_depth"])
    t0 = time.time()

    model = RandomForestRegressor(**RANDOM_FOREST_PARAMS)
    model.fit(X_train, y_train)

    elapsed = time.time() - t0
    logger.info("Random Forest trained in %.1f s", elapsed)

    metrics = {}
    if X_val is not None and y_val is not None:
        y_pred = model.predict(X_val)
        metrics = evaluate_model(y_val, y_pred, "Random Forest")

    return model, metrics


def train_xgboost(X_train: np.ndarray, y_train: np.ndarray,
                  X_val: np.ndarray = None, y_val: np.ndarray = None
                  ) -> tuple[XGBRegressor, dict]:
    """
    Train an XGBoost Regressor with optional early stopping.

    Args:
        X_train: Training feature matrix.
        y_train: Training RUL targets.
        X_val: Validation feature matrix (optional, for early stopping).
        y_val: Validation targets (optional).

    Returns:
        Tuple of (fitted model, evaluation metrics dict).
    """
    logger.info("Training XGBoost (n_estimators=%d, max_depth=%d)",
                XGBOOST_PARAMS["n_estimators"],
                XGBOOST_PARAMS["max_depth"])
    t0 = time.time()

    model = XGBRegressor(
        **{k: v for k, v in XGBOOST_PARAMS.items() if k != "early_stopping_rounds"},
    )

    if X_val is not None and y_val is not None:
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        # XGBoost 3.x uses callbacks for early stopping
        from xgboost.callback import EarlyStopping
        # Re-fit with early stopping
        model2 = XGBRegressor(
            **{k: v for k, v in XGBOOST_PARAMS.items() if k != "early_stopping_rounds"},
            callbacks=[EarlyStopping(rounds=XGBOOST_PARAMS["early_stopping_rounds"])]
        )
        model2.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        model = model2
    else:
        model.fit(X_train, y_train)

    elapsed = time.time() - t0
    logger.info("XGBoost trained in %.1f s", elapsed)

    metrics = {}
    if X_val is not None and y_val is not None:
        y_pred = model.predict(X_val)
        metrics = evaluate_model(y_val, y_pred, "XGBoost")

    return model, metrics


def train_svr(X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray = None, y_val: np.ndarray = None
              ) -> tuple[SVR, dict]:
    """
    Train a Support Vector Regressor.

    Note: SVR can be slow on large datasets. For production, consider
    using a subset or MiniBatchSVR.

    Args:
        X_train: Training feature matrix.
        y_train: Training RUL targets.
        X_val: Validation feature matrix (optional).
        y_val: Validation targets (optional).

    Returns:
        Tuple of (fitted model, evaluation metrics dict).
    """
    logger.info("Training SVR (kernel=%s, C=%s)", SVR_PARAMS["kernel"], SVR_PARAMS["C"])
    t0 = time.time()

    model = SVR(**SVR_PARAMS)
    model.fit(X_train, y_train)

    elapsed = time.time() - t0
    logger.info("SVR trained in %.1f s", elapsed)

    metrics = {}
    if X_val is not None and y_val is not None:
        y_pred = model.predict(X_val)
        metrics = evaluate_model(y_val, y_pred, "SVR")

    return model, metrics


# ─── Model Comparison ────────────────────────────────────────────────────────

def compare_models(all_metrics: dict[str, dict[str, float]]) -> str:
    """
    Select the best model based on NASA Score (primary) and RMSE (secondary).

    Args:
        all_metrics: Dict mapping model name to its evaluation metrics.

    Returns:
        Name of the best model.
    """
    logger.info("=" * 60)
    logger.info("MODEL COMPARISON")
    logger.info("=" * 60)

    # Create comparison table
    rows = []
    for name, metrics in all_metrics.items():
        rows.append({
            "Model": name,
            "RMSE": metrics.get("RMSE", float("inf")),
            "MAE": metrics.get("MAE", float("inf")),
            "R2": metrics.get("R2", -float("inf")),
            "NASA_Score": metrics.get("NASA_Score", float("inf")),
        })

    df = pd.DataFrame(rows).sort_values("NASA_Score").reset_index(drop=True)
    logger.info("\n%s", df.to_string(index=False))

    best = df.iloc[0]["Model"]
    logger.info("Best model: %s (Score=%.2f)", best, df.iloc[0]["NASA_Score"])
    return best


# ─── Model Persistence ───────────────────────────────────────────────────────

def save_model(model, model_name: str, model_dir: str = "models") -> str:
    """
    Save a trained model to disk using joblib.

    Args:
        model: Trained model object.
        model_name: Filename prefix (without extension).
        model_dir: Directory to save the model.

    Returns:
        Full path to the saved model file.
    """
    os.makedirs(model_dir, exist_ok=True)
    path = os.path.join(model_dir, f"{model_name}.joblib")
    joblib.dump(model, path)
    logger.info("Model saved: %s (%.2f MB)", path, os.path.getsize(path) / 1e6)
    return path


def load_model(path: str):
    """
    Load a saved model from disk.

    Args:
        path: Path to the joblib file.

    Returns:
        Loaded model object.
    """
    logger.info("Loading model: %s", path)
    model = joblib.load(path)
    logger.info("Model loaded successfully")
    return model
