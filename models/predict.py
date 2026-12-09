"""
Demand Prediction and Forecasting Service
Generates point forecasts and multi-horizon demand projections for product-city pairs
using the trained 1D CNN model.
"""

import logging
from typing import Dict, Any, Optional, List, Tuple
import pandas as pd
import numpy as np

from config.config import SEQUENCE_LENGTH, FORECAST_HORIZON
from preprocessing.feature_engineering import TimeSeriesPreprocessor
from models.cnn_model import LOYO26DemandForecaster, MovingAverageBaseline

logger = logging.getLogger(__name__)


def predict_product_demand(
    forecaster: LOYO26DemandForecaster,
    preprocessor: TimeSeriesPreprocessor,
    series_df: pd.DataFrame,
    product_id: str,
    city: str,
    horizon_days: int = FORECAST_HORIZON
) -> Dict[str, Any]:
    """
    Predicts next-period demand for an individual (product_id, city) pair.
    """
    sub_df = series_df[(series_df["product_id"] == product_id) & (series_df["city"] == city)].sort_values("date")
    if len(sub_df) < preprocessor.sequence_length:
        logger.warning("Insufficient historical observations for product %s in %s (found %d, need %d).",
                       product_id, city, len(sub_df), preprocessor.sequence_length)
        # Fallback to mean observed demand
        fallback_val = float(sub_df["purchase_quantity"].mean()) if not sub_df.empty else 1.0
        return {
            "product_id": product_id,
            "city": city,
            "predicted_demand": round(fallback_val, 2),
            "baseline_demand": round(fallback_val, 2),
            "method": "insufficient_history_fallback",
            "historical_mean": round(fallback_val, 2)
        }

    # Extract the latest sequence_length days
    recent = sub_df.iloc[-preprocessor.sequence_length:][preprocessor.feature_columns]
    scaled_seq = preprocessor.scaler.transform(recent)
    X_input = np.expand_dims(scaled_seq, axis=0)  # Shape: (1, sequence_length, features)

    # Model inference
    raw_pred = forecaster.predict(X_input)
    predicted_qty = float(preprocessor.inverse_transform_targets(raw_pred)[0])
    predicted_qty = max(0.0, round(predicted_qty, 2))

    # Baseline comparison (7-day Moving Average)
    ma_baseline = MovingAverageBaseline(window=min(7, len(recent)))
    raw_base = ma_baseline.predict(X_input)
    baseline_qty = float(preprocessor.inverse_transform_targets(raw_base)[0])
    baseline_qty = max(0.0, round(baseline_qty, 2))

    return {
        "product_id": product_id,
        "city": city,
        "predicted_demand": predicted_qty,
        "baseline_demand": baseline_qty,
        "method": "1D_CNN",
        "last_observed_demand": float(sub_df["purchase_quantity"].iloc[-1])
    }


def batch_predict_demand(
    forecaster: LOYO26DemandForecaster,
    preprocessor: TimeSeriesPreprocessor,
    series_df: pd.DataFrame,
    active_pairs_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    Performs vector/batch forecasting across all active product-city combinations.
    """
    if active_pairs_df is None:
        pairs = series_df[["product_id", "city"]].drop_duplicates()
    else:
        pairs = active_pairs_df[["product_id", "city"]].drop_duplicates()

    logger.info("Executing batch demand forecasting for %d product-city pairs...", len(pairs))
    results = []
    
    # Group series once for fast slicing
    grouped = {key: grp.sort_values("date") for key, grp in series_df.groupby(["product_id", "city"])}
    ma_calc = MovingAverageBaseline(window=min(7, preprocessor.sequence_length))

    for _, row in pairs.iterrows():
        p_id, city = row["product_id"], row["city"]
        sub = grouped.get((p_id, city))

        if sub is None or len(sub) < preprocessor.sequence_length:
            mean_q = float(sub["purchase_quantity"].mean()) if sub is not None and not sub.empty else 0.5
            results.append({
                "product_id": p_id,
                "city": city,
                "predicted_demand": round(mean_q, 2),
                "baseline_demand": round(mean_q, 2),
                "model_status": "insufficient_history"
            })
            continue

        recent = sub.iloc[-preprocessor.sequence_length:][preprocessor.feature_columns]
        scaled = preprocessor.scaler.transform(recent)
        X_in = np.expand_dims(scaled, axis=0)

        pred_scaled = forecaster.predict(X_in)
        pred_val = float(preprocessor.inverse_transform_targets(pred_scaled)[0])
        pred_val = max(0.0, round(pred_val, 2))

        base_scaled = ma_calc.predict(X_in)
        base_val = float(preprocessor.inverse_transform_targets(base_scaled)[0])
        base_val = max(0.0, round(base_val, 2))

        results.append({
            "product_id": p_id,
            "city": city,
            "predicted_demand": pred_val,
            "baseline_demand": base_val,
            "model_status": "cnn_forecast"
        })

    out_df = pd.DataFrame(results)
    logger.info("Batch forecasting complete. Generated %d predictions.", len(out_df))
    return out_df
