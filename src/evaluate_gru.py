from pathlib import Path
import time

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
import matplotlib.pyplot as plt
import joblib


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SEQUENCE_DIR = PROJECT_ROOT / "dataset" / "processed" / "sequences"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
EVALUATION_DIR = PROJECT_ROOT / "outputs" / "evaluation"

EVALUATION_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# FILE PATHS
# ============================================================

MODEL_FILE = MODEL_DIR / "best_gru.keras"

X_TEST_FILE = SEQUENCE_DIR / "X_test.npy"
Y_TEST_FILE = SEQUENCE_DIR / "y_test.npy"

TARGET_SCALER_FILE = SEQUENCE_DIR / "target_scaler.pkl"

METRICS_FILE = EVALUATION_DIR / "gru_test_metrics.txt"
PREDICTIONS_FILE = EVALUATION_DIR / "gru_test_predictions.npz"

ACTUAL_PREDICTED_PLOT = (
    EVALUATION_DIR / "gru_actual_vs_predicted_24h.png"
)

MULTIPLE_FORECASTS_PLOT = (
    EVALUATION_DIR / "gru_multiple_24h_forecasts.png"
)


# ============================================================
# CONFIGURATION
# ============================================================

FORECAST_HORIZON = 24


# ============================================================
# LOAD TEST DATA
# ============================================================

def load_test_data():

    print("=" * 70)
    print("LOADING GRU TEST DATA")
    print("=" * 70)

    if not X_TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test input file not found:\n{X_TEST_FILE}"
        )

    if not Y_TEST_FILE.exists():
        raise FileNotFoundError(
            f"Test target file not found:\n{Y_TEST_FILE}"
        )

    X_test = np.load(X_TEST_FILE)
    y_test = np.load(Y_TEST_FILE)

    print(f"\nX_test shape: {X_test.shape}")
    print(f"y_test shape: {y_test.shape}")

    return X_test, y_test


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print("\n" + "=" * 70)
    print("LOADING BEST GRU MODEL")
    print("=" * 70)

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"GRU model not found:\n{MODEL_FILE}\n\n"
            "Run train_gru.py first."
        )

    print(f"\nModel file:")
    print(MODEL_FILE)

    model = tf.keras.models.load_model(
        MODEL_FILE
    )

    print("\nGRU model loaded successfully.")

    model.summary()

    return model


# ============================================================
# LOAD TARGET SCALER
# ============================================================

def load_target_scaler():

    print("\n" + "=" * 70)
    print("LOADING TARGET SCALER")
    print("=" * 70)

    if not TARGET_SCALER_FILE.exists():
        raise FileNotFoundError(
            f"Target scaler not found:\n"
            f"{TARGET_SCALER_FILE}"
        )

    target_scaler = joblib.load(
        TARGET_SCALER_FILE
    )

    print(
        f"\nTarget scaler loaded from:\n"
        f"{TARGET_SCALER_FILE}"
    )

    return target_scaler


# ============================================================
# MAKE PREDICTIONS
# ============================================================

def make_predictions(model, X_test):

    print("\n" + "=" * 70)
    print("GENERATING GRU TEST PREDICTIONS")
    print("=" * 70)

    start_time = time.time()

    y_pred = model.predict(
        X_test,
        batch_size=64,
        verbose=1
    )

    prediction_time = time.time() - start_time

    print(
        f"\nPrediction completed in "
        f"{prediction_time:.2f} seconds"
    )

    print(
        f"Prediction shape: {y_pred.shape}"
    )

    return y_pred


# ============================================================
# INVERSE TRANSFORM
# ============================================================

def inverse_transform_predictions(
    y_test,
    y_pred,
    target_scaler
):

    print("\n" + "=" * 70)
    print("CONVERTING PREDICTIONS TO ORIGINAL LOAD SCALE")
    print("=" * 70)

    original_shape = y_test.shape

    # --------------------------------------------------------
    # Flatten because sklearn scaler expects 2D input
    # --------------------------------------------------------

    y_test_flat = y_test.reshape(-1, 1)
    y_pred_flat = y_pred.reshape(-1, 1)

    # --------------------------------------------------------
    # Inverse transform
    # --------------------------------------------------------

    y_test_original = target_scaler.inverse_transform(
        y_test_flat
    ).reshape(original_shape)

    y_pred_original = target_scaler.inverse_transform(
        y_pred_flat
    ).reshape(original_shape)

    print(
        f"\nOriginal y_test shape : "
        f"{y_test_original.shape}"
    )

    print(
        f"Original y_pred shape : "
        f"{y_pred_original.shape}"
    )

    return (
        y_test_original,
        y_pred_original
    )


# ============================================================
# MAPE
# ============================================================

def calculate_mape(y_true, y_pred):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    non_zero_mask = y_true != 0

    if not np.any(non_zero_mask):
        return np.nan

    return np.mean(
        np.abs(
            (
                y_true[non_zero_mask]
                - y_pred[non_zero_mask]
            )
            / y_true[non_zero_mask]
        )
    ) * 100


# ============================================================
# CALCULATE OVERALL METRICS
# ============================================================

def calculate_metrics(
    y_true,
    y_pred
):

    print("\n" + "=" * 70)
    print("CALCULATING GRU TEST METRICS")
    print("=" * 70)

    # --------------------------------------------------------
    # Flatten all 24 forecast horizons
    # --------------------------------------------------------

    y_true_flat = y_true.reshape(-1)
    y_pred_flat = y_pred.reshape(-1)

    # --------------------------------------------------------
    # MAE
    # --------------------------------------------------------

    mae = mean_absolute_error(
        y_true_flat,
        y_pred_flat
    )

    # --------------------------------------------------------
    # RMSE
    # --------------------------------------------------------

    rmse = np.sqrt(
        mean_squared_error(
            y_true_flat,
            y_pred_flat
        )
    )

    # --------------------------------------------------------
    # MAPE
    # --------------------------------------------------------

    mape = calculate_mape(
        y_true_flat,
        y_pred_flat
    )

    # --------------------------------------------------------
    # R²
    # --------------------------------------------------------

    r2 = r2_score(
        y_true_flat,
        y_pred_flat
    )

    # --------------------------------------------------------
    # Presentation metric
    # --------------------------------------------------------

    forecast_accuracy = 100 - mape

    metrics = {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "R2": r2,
        "Forecast_Accuracy": forecast_accuracy
    }

    print("\nGRU TEST RESULTS")
    print("-" * 50)

    print(
        f"MAE  : {mae:.4f}"
    )

    print(
        f"RMSE : {rmse:.4f}"
    )

    print(
        f"MAPE : {mape:.4f}%"
    )

    print(
        f"R²   : {r2:.4f}"
    )

    print(
        f"Forecast Accuracy (100 - MAPE): "
        f"{forecast_accuracy:.4f}%"
    )

    return metrics


# ============================================================
# SAVE METRICS
# ============================================================

def save_metrics(metrics):

    with open(
        METRICS_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "GRU ELECTRICITY DEMAND FORECAST "
            "TEST EVALUATION\n"
        )

        file.write("=" * 70 + "\n\n")

        file.write(
            "Model: Best GRU checkpoint\n"
        )

        file.write(
            "Forecast horizon: 24 hours\n"
        )

        file.write(
            "Test set: Same test set used for LSTM\n\n"
        )

        file.write(
            f"MAE  : {metrics['MAE']:.4f}\n"
        )

        file.write(
            f"RMSE : {metrics['RMSE']:.4f}\n"
        )

        file.write(
            f"MAPE : {metrics['MAPE']:.4f}%\n"
        )

        file.write(
            f"R²   : {metrics['R2']:.4f}\n"
        )

        file.write(
            f"Forecast Accuracy "
            f"(100 - MAPE): "
            f"{metrics['Forecast_Accuracy']:.4f}%\n"
        )

    print(
        f"\nMetrics saved to:\n"
        f"{METRICS_FILE}"
    )


# ============================================================
# SAVE PREDICTIONS
# ============================================================

def save_predictions(
    y_true,
    y_pred
):

    np.savez(
        PREDICTIONS_FILE,
        y_true=y_true,
        y_pred=y_pred
    )

    print(
        f"\nPredictions saved to:\n"
        f"{PREDICTIONS_FILE}"
    )


# ============================================================
# PLOT FIRST 24-HOUR FORECAST
# ============================================================

def create_first_forecast_plot(
    y_true,
    y_pred
):

    print("\nCreating first 24-hour forecast plot...")

    hours = np.arange(
        1,
        FORECAST_HORIZON + 1
    )

    plt.figure(
        figsize=(12, 6)
    )

    plt.plot(
        hours,
        y_true[0],
        marker="o",
        linewidth=2,
        label="Actual"
    )

    plt.plot(
        hours,
        y_pred[0],
        marker="o",
        linewidth=2,
        label="GRU Predicted"
    )

    plt.xlabel(
        "Forecast Horizon (Hour)"
    )

    plt.ylabel(
        "Electricity Load"
    )

    plt.title(
        "GRU: Actual vs Predicted - First 24-Hour Forecast"
    )

    plt.xticks(
        range(1, FORECAST_HORIZON + 1)
    )

    plt.legend()

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        ACTUAL_PREDICTED_PLOT,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Plot saved to:\n"
        f"{ACTUAL_PREDICTED_PLOT}"
    )


# ============================================================
# PLOT MULTIPLE FORECASTS
# ============================================================

def create_multiple_forecasts_plot(
    y_true,
    y_pred
):

    print(
        "\nCreating multiple 24-hour forecast plot..."
    )

    hours = np.arange(
        1,
        FORECAST_HORIZON + 1
    )

    # Plot up to 5 test samples
    n_samples = min(
        5,
        len(y_true)
    )

    plt.figure(
        figsize=(12, 7)
    )

    for i in range(n_samples):

        plt.plot(
            hours,
            y_true[i],
            linewidth=1.5,
            alpha=0.7,
            label=f"Actual {i + 1}"
        )

        plt.plot(
            hours,
            y_pred[i],
            linestyle="--",
            linewidth=1.5,
            alpha=0.7,
            label=f"GRU Predicted {i + 1}"
        )

    plt.xlabel(
        "Forecast Horizon (Hour)"
    )

    plt.ylabel(
        "Electricity Load"
    )

    plt.title(
        "GRU: Multiple 24-Hour Forecasts"
    )

    plt.xticks(
        range(1, FORECAST_HORIZON + 1)
    )

    plt.legend(
        ncol=2,
        fontsize=8
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        MULTIPLE_FORECASTS_PLOT,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Plot saved to:\n"
        f"{MULTIPLE_FORECASTS_PLOT}"
    )


# ============================================================
# DISPLAY SAMPLE PREDICTION
# ============================================================

def display_sample_prediction(
    y_true,
    y_pred
):

    print("\n" + "=" * 70)
    print("SAMPLE 24-HOUR GRU FORECAST")
    print("=" * 70)

    print(
        f"\n{'Hour':>6}"
        f"{'Actual':>15}"
        f"{'Predicted':>15}"
        f"{'Absolute Error':>18}"
    )

    print("-" * 58)

    for hour in range(
        FORECAST_HORIZON
    ):

        actual = y_true[0, hour]
        predicted = y_pred[0, hour]

        error = abs(
            actual - predicted
        )

        print(
            f"{hour + 1:>6}"
            f"{actual:>15.2f}"
            f"{predicted:>15.2f}"
            f"{error:>18.2f}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("GRU ELECTRICITY DEMAND FORECAST EVALUATION")
    print("=" * 70)

    # --------------------------------------------------------
    # TensorFlow information
    # --------------------------------------------------------

    print(
        f"\nTensorFlow version: "
        f"{tf.__version__}"
    )

    # --------------------------------------------------------
    # Load test data
    # --------------------------------------------------------

    X_test, y_test = load_test_data()

    # --------------------------------------------------------
    # Validate test shape
    # --------------------------------------------------------

    if y_test.shape[1] != FORECAST_HORIZON:

        raise ValueError(
            f"Expected {FORECAST_HORIZON} "
            f"forecast horizons, "
            f"but received {y_test.shape[1]}"
        )

    # --------------------------------------------------------
    # Load model
    # --------------------------------------------------------

    model = load_model()

    # --------------------------------------------------------
    # Load scaler
    # --------------------------------------------------------

    target_scaler = load_target_scaler()

    # --------------------------------------------------------
    # Predict
    # --------------------------------------------------------

    y_pred = make_predictions(
        model,
        X_test
    )

    # --------------------------------------------------------
    # Inverse transform
    # --------------------------------------------------------

    (
        y_true_original,
        y_pred_original
    ) = inverse_transform_predictions(
        y_test,
        y_pred,
        target_scaler
    )

    # --------------------------------------------------------
    # Calculate metrics
    # --------------------------------------------------------

    metrics = calculate_metrics(
        y_true_original,
        y_pred_original
    )

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    save_metrics(
        metrics
    )

    # --------------------------------------------------------
    # Save predictions
    # --------------------------------------------------------

    save_predictions(
        y_true_original,
        y_pred_original
    )

    # --------------------------------------------------------
    # Display sample forecast
    # --------------------------------------------------------

    display_sample_prediction(
        y_true_original,
        y_pred_original
    )

    # --------------------------------------------------------
    # Create plots
    # --------------------------------------------------------

    create_first_forecast_plot(
        y_true_original,
        y_pred_original
    )

    create_multiple_forecasts_plot(
        y_true_original,
        y_pred_original
    )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("GRU EVALUATION COMPLETED")
    print("=" * 70)

    print("\nGenerated files:")

    print(
        f"\n1. Metrics:"
        f"\n   {METRICS_FILE}"
    )

    print(
        f"\n2. Predictions:"
        f"\n   {PREDICTIONS_FILE}"
    )

    print(
        f"\n3. Actual vs Predicted plot:"
        f"\n   {ACTUAL_PREDICTED_PLOT}"
    )

    print(
        f"\n4. Multiple forecasts plot:"
        f"\n   {MULTIPLE_FORECASTS_PLOT}"
    )

    print("\n" + "=" * 70)
    print("GRU TEST METRICS")
    print("=" * 70)

    print(
        f"\nMAE  : {metrics['MAE']:.4f}"
    )

    print(
        f"RMSE : {metrics['RMSE']:.4f}"
    )

    print(
        f"MAPE : {metrics['MAPE']:.4f}%"
    )

    print(
        f"R²   : {metrics['R2']:.4f}"
    )

    print(
        f"100 - MAPE: "
        f"{metrics['Forecast_Accuracy']:.4f}%"
    )

    print("\nNext step:")
    print(
        "Run analyze_forecasts.py using the GRU predictions "
        "to calculate Hour 1-24 performance."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()