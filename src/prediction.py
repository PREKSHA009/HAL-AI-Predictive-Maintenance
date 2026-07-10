"""
Prediction Module
==================
Provides inference capabilities for a trained model, including
RUL prediction, risk classification, and maintenance recommendations.
"""

import logging

import numpy as np
import pandas as pd

from src.config import RUL_CRITICAL, RUL_NORMAL, RUL_WARNING
from src.logger import get_logger

logger = get_logger(__name__, "prediction.log")


def predict_rul(model, features: np.ndarray) -> np.ndarray:
    """
    Predict Remaining Useful Life for given feature data.

    Args:
        model: Trained regression model.
        features: Feature matrix (n_samples × n_features).

    Returns:
        Array of predicted RUL values.
    """
    y_pred = model.predict(features)
    y_pred = np.maximum(y_pred, 0)  # RUL cannot be negative
    return y_pred


def classify_risk(rul: float) -> str:
    """
    Classify engine condition based on predicted RUL.

    Args:
        rul: Predicted Remaining Useful Life in cycles.

    Returns:
        Risk level string: "CRITICAL", "WARNING", "NORMAL", or "HEALTHY".
    """
    if rul <= RUL_CRITICAL:
        return "CRITICAL"
    elif rul <= RUL_WARNING:
        return "WARNING"
    elif rul <= RUL_NORMAL:
        return "NORMAL"
    else:
        return "HEALTHY"


def get_maintenance_recommendation(risk: str, rul: float) -> str:
    """
    Generate a maintenance recommendation based on risk level and RUL.

    Args:
        risk: Risk level from classify_risk().
        rul: Predicted RUL in cycles.

    Returns:
        Human-readable maintenance recommendation.
    """
    recommendations = {
        "CRITICAL": (
            f"🔴 IMMEDIATE MAINTENANCE REQUIRED\n"
            f"Predicted RUL: {rul:.1f} cycles\n"
            f"The engine is in critical condition with very low remaining useful life. "
            f"Ground the aircraft immediately and perform a full engine inspection. "
            f"Check for HPC (High-Pressure Compressor) degradation signs and replace "
            f"affected components before next flight."
        ),
        "WARNING": (
            f"🟡 SCHEDULE MAINTENANCE WITHIN {int(rul)} CYCLES\n"
            f"Predicted RUL: {rul:.1f} cycles\n"
            f"The engine shows moderate degradation. Schedule maintenance inspection "
            f"within the predicted remaining life. Monitor sensor readings closely, "
            f"especially temperature and pressure sensors, for accelerated degradation."
        ),
        "NORMAL": (
            f"🟢 ROUTINE MONITORING\n"
            f"Predicted RUL: {rul:.1f} cycles\n"
            f"The engine is operating within normal parameters but approaching "
            f"the maintenance threshold. Continue routine monitoring and plan for "
            f"inspection within the next operational cycle block."
        ),
        "HEALTHY": (
            f"✅ NO ACTION REQUIRED\n"
            f"Predicted RUL: {rul:.1f} cycles\n"
            f"The engine is in healthy condition with sufficient remaining useful life. "
            f"Continue normal operations with standard monitoring intervals."
        ),
    }
    return recommendations.get(risk, "UNKNOWN")


def predict_engine_health(
    model, features: np.ndarray, unit_numbers: np.ndarray = None
) -> pd.DataFrame:
    """
    Full engine health prediction pipeline.

    Args:
        model: Trained regression model.
        features: Feature matrix for prediction.
        unit_numbers: Optional engine IDs for labeling.

    Returns:
        DataFrame with predictions, risk levels, and recommendations.
    """
    rul_predictions = predict_rul(model, features)

    results = pd.DataFrame({
        "predicted_rul": rul_predictions,
        "risk_level": [classify_risk(r) for r in rul_predictions],
        "recommendation": [
            get_maintenance_recommendation(r, v)
            for r, v in zip(
                [classify_risk(r) for r in rul_predictions],
                rul_predictions,
            )
        ],
    })

    if unit_numbers is not None:
        results["unit_number"] = unit_numbers

    logger.info(
        "Predictions complete — %d engines, "
        "Critical: %d, Warning: %d, Normal: %d, Healthy: %d",
        len(results),
        (results["risk_level"] == "CRITICAL").sum(),
        (results["risk_level"] == "WARNING").sum(),
        (results["risk_level"] == "NORMAL").sum(),
        (results["risk_level"] == "HEALTHY").sum(),
    )
    return results
