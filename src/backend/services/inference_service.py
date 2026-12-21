"""Historical E1 LSTM inference for retrospective GEFCom2014 backtesting.

The model receives only:
  * 168 historical rows with the exact 47 E1 features
  * 24 known calendar rows with the exact 13 temporal features

The subsequent 24 LOAD values are accessed only after prediction for evaluation.
This service does not produce a live Assam demand forecast.
"""
from functools import lru_cache
import os
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from backend.config import PROJECT_ROOT
from backend.services.history_service import (
    load_history,
    LOOKBACK,
    HORIZON,
    LOAD_FEATURES,
    TEMPORAL_FEATURES,
    E1_FEATURES,
)


class InferenceError(RuntimeError):
    """Raised when the selected model or its artifacts cannot be used."""


DEFAULT_MODEL_DIR = PROJECT_ROOT / "models" / "research" / "E1_S42"
DEFAULT_SCALER_DIR = (
    PROJECT_ROOT / "dataset" / "processed" / "research_corrected" / "E1"
)


def _model_path() -> Path:
    return Path(os.getenv("ELECTRA_E1_MODEL_PATH", str(DEFAULT_MODEL_DIR / "best_model.keras")))


def _history_scaler_path() -> Path:
    return Path(os.getenv("ELECTRA_E1_HISTORY_SCALER", str(DEFAULT_SCALER_DIR / "history_scaler.pkl")))


def _target_scaler_path() -> Path:
    return Path(os.getenv("ELECTRA_E1_TARGET_SCALER", str(DEFAULT_SCALER_DIR / "target_scaler.pkl")))


@lru_cache(maxsize=1)
def _load_artifacts():
    """Load model and the exact E1 training scalers once per API process."""
    model_path = _model_path()
    history_scaler_path = _history_scaler_path()
    target_scaler_path = _target_scaler_path()

    for path, label in (
        (model_path, "E1 model checkpoint"),
        (history_scaler_path, "E1 history scaler"),
        (target_scaler_path, "E1 target scaler"),
    ):
        if not path.is_file():
            raise InferenceError(f"{label} not found: {path}")

    try:
        # Import lazily so historical-data endpoints remain available even if
        # TensorFlow is not installed in the API environment.
        from tensorflow.keras.models import load_model

        model = load_model(model_path, compile=False)
        history_scaler = joblib.load(history_scaler_path)
        target_scaler = joblib.load(target_scaler_path)
    except Exception as exc:
        raise InferenceError(f"Could not load E1 inference artifacts: {exc}") from exc

    if len(getattr(model, "inputs", [])) != 2:
        raise InferenceError(
            "Expected the E1 encoder-decoder model to have two inputs "
            "(historical features and future calendar features)."
        )

    expected_history = (None, LOOKBACK, len(E1_FEATURES))
    expected_future = (None, HORIZON, len(TEMPORAL_FEATURES))
    actual_shapes = [tuple(tensor.shape) for tensor in model.inputs]

    if actual_shapes[0][1:] != expected_history[1:]:
        raise InferenceError(
            f"Unexpected first model input shape {actual_shapes[0]}; "
            f"expected (batch, {LOOKBACK}, {len(E1_FEATURES)})."
        )
    if actual_shapes[1][1:] != expected_future[1:]:
        raise InferenceError(
            f"Unexpected second model input shape {actual_shapes[1]}; "
            f"expected (batch, {HORIZON}, {len(TEMPORAL_FEATURES)})."
        )

    if getattr(history_scaler, "n_features_in_", None) != len(E1_FEATURES):
        raise InferenceError(
            f"History scaler expects {getattr(history_scaler, 'n_features_in_', 'unknown')} "
            f"features; E1 requires {len(E1_FEATURES)}."
        )
    if getattr(target_scaler, "n_features_in_", None) != 1:
        raise InferenceError("Target scaler must be fitted on the single LOAD target.")

    return model, history_scaler, target_scaler


def _parse_origin(origin: str) -> pd.Timestamp:
    try:
        timestamp = pd.Timestamp(origin)
    except Exception as exc:
        raise ValueError("origin must be a valid ISO-8601 datetime.") from exc
    if pd.isna(timestamp):
        raise ValueError("origin must be a valid ISO-8601 datetime.")
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_localize(None)
    return timestamp


def _calculate_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    actual = np.asarray(actual, dtype=np.float64).reshape(-1)
    predicted = np.asarray(predicted, dtype=np.float64).reshape(-1)

    errors = predicted - actual
    absolute_errors = np.abs(errors)
    mae = float(np.mean(absolute_errors))
    rmse = float(np.sqrt(np.mean(np.square(errors))))

    nonzero = np.abs(actual) > 1e-8
    mape = (
        float(np.mean(absolute_errors[nonzero] / np.abs(actual[nonzero])) * 100.0)
        if np.any(nonzero) else None
    )

    denominator = np.abs(actual) + np.abs(predicted)
    valid = denominator > 1e-8
    smape = (
        float(np.mean(2.0 * absolute_errors[valid] / denominator[valid]) * 100.0)
        if np.any(valid) else None
    )

    ss_res = float(np.sum(np.square(errors)))
    ss_tot = float(np.sum(np.square(actual - np.mean(actual))))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else None

    return {
        "mae": mae,
        "rmse": rmse,
        "mape_percent": mape,
        "smape_percent": smape,
        "r2": r2,
    }


def run_historical_forecast(origin: str) -> dict:
    """Predict a historical 24-hour target window and then score it."""
    frame = load_history()
    timestamp = _parse_origin(origin)

    matches = frame.index[frame["DATETIME"].eq(timestamp)].tolist()
    if not matches:
        raise ValueError(f"No exact hourly dataset row exists for origin {timestamp}.")

    idx = matches[0]
    if idx < LOOKBACK - 1 or idx + HORIZON >= len(frame):
        raise ValueError(
            "This timestamp does not have a complete 168-hour history "
            "and 24-hour actual target window."
        )

    history = frame.iloc[idx - LOOKBACK + 1: idx + 1]
    future = frame.iloc[idx + 1: idx + HORIZON + 1]

    if len(history) != LOOKBACK or len(future) != HORIZON:
        raise InferenceError("Could not construct complete history and forecast windows.")

    # Preserve the exact training feature order from build_research_dataset.py.
    history_raw = history[E1_FEATURES].to_numpy(dtype=np.float32)
    future_calendar = future[TEMPORAL_FEATURES].to_numpy(dtype=np.float32)

    model, history_scaler, target_scaler = _load_artifacts()

    try:
        history_scaled = history_scaler.transform(history_raw).astype(np.float32)
        prediction_scaled = model.predict(
            [
                history_scaled[np.newaxis, ...],
                future_calendar[np.newaxis, ...],
            ],
            verbose=0,
        )
        prediction_scaled = np.asarray(prediction_scaled, dtype=np.float32).reshape(-1, 1)
        if prediction_scaled.shape[0] != HORIZON:
            raise InferenceError(
                f"Model returned {prediction_scaled.shape[0]} values; expected {HORIZON}."
            )
        predicted_load = target_scaler.inverse_transform(
            prediction_scaled
        ).reshape(-1)
    except InferenceError:
        raise
    except Exception as exc:
        raise InferenceError(f"E1 prediction failed: {exc}") from exc

    # Actual future LOAD is deliberately read only after model.predict().
    actual_load = future["LOAD"].to_numpy(dtype=np.float64)
    metrics = _calculate_metrics(actual_load, predicted_load)

    prediction_rows = []
    for time_value, predicted, actual in zip(
        future["DATETIME"], predicted_load, actual_load
    ):
        prediction_rows.append({
            "time": pd.Timestamp(time_value).isoformat(),
            "predicted_load": float(predicted),
            "actual_load": float(actual),
            "absolute_error": float(abs(predicted - actual)),
        })

    history_rows = [
        {
            "time": pd.Timestamp(row.DATETIME).isoformat(),
            "load": float(row.LOAD),
        }
        for row in history[["DATETIME", "LOAD"]].itertuples(index=False)
    ]

    return {
        "dataset": "GEFCom2014 processed research features",
        "data_type": "historical_backtest",
        "forecast_status": "completed_retrospective_evaluation",
        "model": {
            "name": "E1_S42",
            "experiment": "E1",
            "checkpoint": str(_model_path()),
            "description": "LSTM using historical load, temporal and historical weather features",
        },
        "origin": pd.Timestamp(frame.iloc[idx]["DATETIME"]).isoformat(),
        "lookback_hours": LOOKBACK,
        "horizon_hours": HORIZON,
        "input_shapes": {
            "history": [1, LOOKBACK, len(E1_FEATURES)],
            "future_calendar": [1, HORIZON, len(TEMPORAL_FEATURES)],
        },
        "history": history_rows,
        "predictions": prediction_rows,
        "metrics": metrics,
        "note": (
            "Retrospective GEFCom2014 backtest. The 24 actual LOAD values are "
            "used only after prediction to calculate evaluation metrics. "
            "This is not a live forecast for Assam or another current region."
        ),
    }
