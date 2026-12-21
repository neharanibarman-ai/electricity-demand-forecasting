import sys
from pathlib import Path

import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from tensorflow.keras.models import load_model


# ============================================================
# Make src directory importable
# ============================================================

SRC_DIR = Path(__file__).resolve().parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from config import PROCESSED_DIR


# ============================================================
# Paths
# ============================================================

PROJECT_ROOT = (
    Path(__file__).resolve().parent.parent
)

SEQUENCE_DIR = (
    PROCESSED_DIR / "sequences"
)

MODEL_DIR = (
    PROJECT_ROOT / "outputs" / "models"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "outputs" / "evaluation"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


MODEL_FILE = (
    MODEL_DIR / "best_lstm.keras"
)

X_TEST_FILE = (
    SEQUENCE_DIR / "X_test.npy"
)

Y_TEST_FILE = (
    SEQUENCE_DIR / "y_test.npy"
)

TARGET_SCALER_FILE = (
    SEQUENCE_DIR / "target_scaler.pkl"
)

HISTORY_FILE = (
    MODEL_DIR / "training_history.npy"
)


# ============================================================
# MAPE calculation
# ============================================================

def calculate_mape(y_true, y_pred):
    """
    Calculate Mean Absolute Percentage Error.

    Avoid division by zero by excluding zero-valued
    actual observations.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    mask = y_true != 0

    if not np.any(mask):
        return np.nan

    return np.mean(
        np.abs(
            (y_true[mask] - y_pred[mask])
            / y_true[mask]
        )
    ) * 100


# ============================================================
# Main evaluation
# ============================================================

def evaluate_model():

    print("==========================================")
    print("ELECTRICITY DEMAND LSTM EVALUATION")
    print("==========================================")

    # ========================================================
    # 1. Check files
    # ========================================================

    required_files = [
        MODEL_FILE,
        X_TEST_FILE,
        Y_TEST_FILE,
        TARGET_SCALER_FILE,
    ]

    for file_path in required_files:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Required file not found:\n"
                f"{file_path}"
            )

    # ========================================================
    # 2. Load test data
    # ========================================================

    print("\nLoading test data...")

    X_test = np.load(
        X_TEST_FILE
    )

    y_test_scaled = np.load(
        Y_TEST_FILE
    )

    print(
        f"X_test: {X_test.shape}"
    )

    print(
        f"y_test: {y_test_scaled.shape}"
    )

    # ========================================================
    # 3. Load target scaler
    # ========================================================

    print("\nLoading target scaler...")

    target_scaler = joblib.load(
        TARGET_SCALER_FILE
    )

    # ========================================================
    # 4. Load best LSTM model
    # ========================================================

    print("\nLoading best LSTM model...")

    print(
        f"Model:\n{MODEL_FILE}"
    )

    model = load_model(
        MODEL_FILE
    )

    # ========================================================
    # 5. Generate predictions
    # ========================================================

    print("\n==========================================")
    print("GENERATING TEST PREDICTIONS")
    print("==========================================")

    y_pred_scaled = model.predict(
        X_test,
        batch_size=64,
        verbose=1
    )

    print(
        f"\nPrediction shape: "
        f"{y_pred_scaled.shape}"
    )

    # ========================================================
    # 6. Convert scaled values back to original LOAD units
    # ========================================================

    print(
        "\nConverting predictions back "
        "to original LOAD scale..."
    )

    y_test = target_scaler.inverse_transform(
        y_test_scaled.reshape(-1, 1)
    ).reshape(
        y_test_scaled.shape
    )

    y_pred = target_scaler.inverse_transform(
        y_pred_scaled.reshape(-1, 1)
    ).reshape(
        y_pred_scaled.shape
    )

    # ========================================================
    # 7. Flatten 24-hour forecasts
    # ========================================================

    y_true_flat = y_test.flatten()

    y_pred_flat = y_pred.flatten()

    # ========================================================
    # 8. Calculate metrics
    # ========================================================

    print("\n==========================================")
    print("TEST SET PERFORMANCE")
    print("==========================================")

    # MAE
    mae = mean_absolute_error(
        y_true_flat,
        y_pred_flat
    )

    # RMSE
    rmse = np.sqrt(
        mean_squared_error(
            y_true_flat,
            y_pred_flat
        )
    )

    # MAPE
    mape = calculate_mape(
        y_true_flat,
        y_pred_flat
    )

    # R²
    r2 = r2_score(
        y_true_flat,
        y_pred_flat
    )

    # --------------------------------------------------------
    # Forecast accuracy
    # --------------------------------------------------------

    forecast_accuracy = (
        100 - mape
    )

    # ========================================================
    # 9. Print results
    # ========================================================

    print(
        f"\nMAE  : {mae:.4f}"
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
        f"\nForecast Accuracy "
        f"(100 - MAPE): "
        f"{forecast_accuracy:.2f}%"
    )

    # ========================================================
    # 10. Save metrics
    # ========================================================

    metrics_file = (
        OUTPUT_DIR / "test_metrics.txt"
    )

    with open(
        metrics_file,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "ELECTRICITY DEMAND "
            "FORECASTING - TEST RESULTS\n"
        )

        file.write(
            "====================================\n\n"
        )

        file.write(
            f"MAE  : {mae:.4f}\n"
        )

        file.write(
            f"RMSE : {rmse:.4f}\n"
        )

        file.write(
            f"MAPE : {mape:.4f}%\n"
        )

        file.write(
            f"R2   : {r2:.4f}\n"
        )

        file.write(
            f"Forecast Accuracy "
            f"(100 - MAPE): "
            f"{forecast_accuracy:.2f}%\n"
        )

    # ========================================================
    # 11. Save predictions
    # ========================================================

    predictions_file = (
        OUTPUT_DIR / "test_predictions.npz"
    )

    np.savez(
        predictions_file,
        y_true=y_test,
        y_pred=y_pred
    )

    # ========================================================
    # 12. Plot Actual vs Predicted
    # ========================================================

    print(
        "\nCreating Actual vs Predicted plot..."
    )

    # Use the first test sample.
    # It contains the next 24 hours.

    first_actual = y_test[0]

    first_predicted = y_pred[0]

    hours = np.arange(
        1,
        len(first_actual) + 1
    )

    plt.figure(
        figsize=(12, 6)
    )

    plt.plot(
        hours,
        first_actual,
        label="Actual Load"
    )

    plt.plot(
        hours,
        first_predicted,
        label="Predicted Load"
    )

    plt.xlabel(
        "Forecast Horizon (Hour)"
    )

    plt.ylabel(
        "Electricity Load"
    )

    plt.title(
        "24-Hour Electricity Demand Forecast"
    )

    plt.legend()

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    forecast_plot = (
        OUTPUT_DIR
        / "actual_vs_predicted_24h.png"
    )

    plt.savefig(
        forecast_plot,
        dpi=300
    )

    plt.close()

    # ========================================================
    # 13. Plot multiple forecast samples
    # ========================================================

    print(
        "Creating multi-sample forecast plot..."
    )

    number_of_samples = min(
        5,
        len(y_test)
    )

    plt.figure(
        figsize=(14, 7)
    )

    for i in range(
        number_of_samples
    ):

        plt.plot(
            hours,
            y_test[i],
            linestyle="-",
            alpha=0.7,
            label=f"Actual {i + 1}"
        )

        plt.plot(
            hours,
            y_pred[i],
            linestyle="--",
            alpha=0.7,
            label=f"Predicted {i + 1}"
        )

    plt.xlabel(
        "Forecast Horizon (Hour)"
    )

    plt.ylabel(
        "Electricity Load"
    )

    plt.title(
        "Multiple 24-Hour Electricity Demand Forecasts"
    )

    plt.legend(
        fontsize=8
    )

    plt.grid(
        alpha=0.3
    )

    plt.tight_layout()

    multi_plot = (
        OUTPUT_DIR
        / "multiple_24h_forecasts.png"
    )

    plt.savefig(
        multi_plot,
        dpi=300
    )

    plt.close()

    # ========================================================
    # 14. Plot training history
    # ========================================================

    if HISTORY_FILE.exists():

        print(
            "Creating training history plot..."
        )

        history = np.load(
            HISTORY_FILE,
            allow_pickle=True
        ).item()

        plt.figure(
            figsize=(12, 6)
        )

        plt.plot(
            history["loss"],
            label="Training Loss"
        )

        plt.plot(
            history["val_loss"],
            label="Validation Loss"
        )

        plt.xlabel(
            "Epoch"
        )

        plt.ylabel(
            "MAE Loss"
        )

        plt.title(
            "LSTM Training and Validation Loss"
        )

        plt.legend()

        plt.grid(
            alpha=0.3
        )

        plt.tight_layout()

        history_plot = (
            OUTPUT_DIR
            / "training_validation_loss.png"
        )

        plt.savefig(
            history_plot,
            dpi=300
        )

        plt.close()

    # ========================================================
    # 15. Show sample predictions
    # ========================================================

    print("\n==========================================")
    print("SAMPLE 24-HOUR FORECAST")
    print("==========================================")

    print(
        "\nHour | Actual | Predicted"
    )

    print(
        "-----|--------|----------"
    )

    for i in range(
        min(24, len(first_actual))
    ):

        print(
            f"{i + 1:4d} | "
            f"{first_actual[i]:7.2f} | "
            f"{first_predicted[i]:9.2f}"
        )

    # ========================================================
    # 16. Final output
    # ========================================================

    print("\n==========================================")
    print("EVALUATION COMPLETE")
    print("==========================================")

    print(
        f"\nMetrics:\n{metrics_file}"
    )

    print(
        f"\nPredictions:\n{predictions_file}"
    )

    print(
        f"\nForecast plot:\n{forecast_plot}"
    )

    print(
        f"\nMultiple forecasts:\n{multi_plot}"
    )

    if HISTORY_FILE.exists():

        print(
            f"\nTraining history plot:\n"
            f"{history_plot}"
        )

    print("\n==========================================")
    print("FINAL MODEL PERFORMANCE")
    print("==========================================")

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
        f"Forecast Accuracy: "
        f"{forecast_accuracy:.2f}%"
    )


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    evaluate_model()