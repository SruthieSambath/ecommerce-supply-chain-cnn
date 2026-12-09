"""
CNN Model Training Pipeline
Trains the 1D CNN demand forecasting model on chronological time-series sequences.
Uses MSE loss, Adam optimizer, early stopping, and logs epoch-by-epoch loss metrics.
"""

import logging
from pathlib import Path
from typing import Dict, Any, Optional, Tuple
import numpy as np

from config.config import (
    EPOCHS, BATCH_SIZE, CNN_MODEL_PATH, CNN_WEIGHTS_PATH, REPORTS_DIR
)
from models.cnn_model import (
    LOYO26DemandForecaster, HAS_TENSORFLOW
)

logger = logging.getLogger(__name__)


def train_cnn_forecaster(
    data_dict: Dict[str, Any],
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    save_path: Optional[Path] = None
) -> Tuple[LOYO26DemandForecaster, Dict[str, Any]]:
    """
    Trains the 1D CNN demand forecasting model using chronological sequences.
    """
    X_train = data_dict["X_train"]
    y_train = data_dict["y_train"]
    X_val = data_dict["X_val"]
    y_val = data_dict["y_val"]

    if len(X_train) == 0:
        raise ValueError("X_train contains 0 sample sequences. Cannot train CNN.")

    input_shape = (X_train.shape[1], X_train.shape[2])
    logger.info("Initializing 1D CNN model with input shape: %s (samples=%d, val_samples=%d)",
                input_shape, len(X_train), len(X_val))

    forecaster = LOYO26DemandForecaster(input_shape=input_shape)
    history = forecaster.fit(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=epochs,
        batch_size=batch_size
    )

    # Save trained model artifacts
    forecaster.save(save_path)
    logger.info("Model training successfully completed. Final train loss: %.6f, val loss: %.6f",
                history.get("loss", [-1])[-1], history.get("val_loss", [-1])[-1])

    return forecaster, history
