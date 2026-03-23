"""
LSTM model for intraday price direction classification.

Task: Given the last N bars of technical features, predict whether
      the close price will be higher (1=BUY) or lower (0=SELL) in
      FORECAST_BARS bars ahead.

Architecture: LSTM(128) → Dropout → LSTM(64) → Dropout → Dense(1, sigmoid)
"""

from __future__ import annotations

from config.logging_config import get_logger
from config.settings import LSTM_SEQUENCE_LEN

logger = get_logger(__name__)


def build_lstm_model(n_features: int, sequence_len: int = LSTM_SEQUENCE_LEN):
    """
    Build and compile the LSTM direction classifier.

    Args:
        n_features   : number of input features per timestep
        sequence_len : number of past bars fed as input

    Returns:
        Compiled Keras model
    """
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models, optimizers
    except ImportError:
        raise ImportError("TensorFlow is not installed. Run: pip install tensorflow>=2.18.0")

    model = models.Sequential([
        layers.Input(shape=(sequence_len, n_features)),
        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.2),
        layers.LSTM(64, return_sequences=False),
        layers.Dropout(0.2),
        layers.Dense(32, activation="relu"),
        layers.Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    logger.info(
        "LSTM model built: input=(%d, %d) params=%d",
        sequence_len, n_features, model.count_params()
    )
    return model
