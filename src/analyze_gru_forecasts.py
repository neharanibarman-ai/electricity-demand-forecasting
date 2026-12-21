from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EVALUATION_DIR = PROJECT_ROOT / "outputs" / "evaluation"

PREDICTIONS_FILE = (
    EVALUATION_DIR / "gru_test_predictions.npz"
)

HOURLY_METRICS_FILE = (
    EVALUATION_DIR / "gru_hourly_metrics.csv"
)

SUMMARY_FILE = (
    EVALUATION_DIR / "gru_forecast_analysis_summary.txt"
)

MAE_PLOT = (
    EVALUATION_DIR / "gru_mae_by_forecast_horizon.png"
)

RMSE_PLOT = (
    EVALUATION_DIR / "gru_rmse_by_forecast_horizon.png"
)

MAPE_PLOT = (
    EVALUATION_DIR / "gru_mape_by_forecast_horizon.png"
)

ALL_METRICS_PLOT = (
    EVALUATION_DIR / "gru_all_metrics_by_horizon.png"
)


# ============================================================
# CONFIGURATION
# ============================================================

FORECAST_HORIZON = 24


# ============================================================
# MAPE FUNCTION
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
# LOAD GRU PREDICTIONS
# ============================================================

def load_predictions():

    print("=" * 70)
    print("LOADING GRU TEST PREDICTIONS")
    print("=" * 70)

    if not PREDICTIONS_FILE.exists():

        raise FileNotFoundError(
            f"\nGRU prediction file not found:\n"
            f"{PREDICTIONS_FILE}\n\n"
            "Run evaluate_gru.py first."
        )

    data = np.load(
        PREDICTIONS_FILE
    )

    print(
        f"\nPrediction file:\n"
        f"{PREDICTIONS_FILE}"
    )

    print(
        f"\nAvailable arrays: "
        f"{data.files}"
    )

    y_true = data["y_true"]
    y_pred = data["y_pred"]

    print(
        f"\ny_true shape: "
        f"{y_true.shape}"
    )

    print(
        f"y_pred shape: "
        f"{y_pred.shape}"
    )

    return y_true, y_pred


# ============================================================
# CALCULATE HOURLY METRICS
# ============================================================

def calculate_hourly_metrics(
    y_true,
    y_pred
):

    print("\n" + "=" * 70)
    print("CALCULATING GRU METRICS FOR EACH FORECAST HORIZON")
    print("=" * 70)

    rows = []

    for hour in range(
        FORECAST_HORIZON
    ):

        actual = y_true[:, hour]

        predicted = y_pred[:, hour]

        # ----------------------------------------------------
        # MAE
        # ----------------------------------------------------

        mae = mean_absolute_error(
            actual,
            predicted
        )

        # ----------------------------------------------------
        # RMSE
        # ----------------------------------------------------

        rmse = np.sqrt(
            mean_squared_error(
                actual,
                predicted
            )
        )

        # ----------------------------------------------------
        # MAPE
        # ----------------------------------------------------

        mape = calculate_mape(
            actual,
            predicted
        )

        # ----------------------------------------------------
        # Presentation metric
        # ----------------------------------------------------

        accuracy = 100 - mape

        rows.append({
            "forecast_hour": hour + 1,
            "mae": mae,
            "rmse": rmse,
            "mape_percent": mape,
            "forecast_accuracy_percent": accuracy
        })

    metrics_df = pd.DataFrame(
        rows
    )

    return metrics_df


# ============================================================
# DISPLAY METRICS
# ============================================================

def display_metrics(
    metrics_df
):

    print("\n")
    print("=" * 95)
    print("GRU 24-HOUR FORECAST PERFORMANCE")
    print("=" * 95)

    display_df = metrics_df.copy()

    display_df["mae"] = (
        display_df["mae"].round(4)
    )

    display_df["rmse"] = (
        display_df["rmse"].round(4)
    )

    display_df["mape_percent"] = (
        display_df["mape_percent"].round(4)
    )

    display_df["forecast_accuracy_percent"] = (
        display_df[
            "forecast_accuracy_percent"
        ].round(4)
    )

    print(
        display_df.to_string(
            index=False
        )
    )

    print(
        "\n" + "=" * 95
    )


# ============================================================
# SAVE CSV
# ============================================================

def save_metrics_csv(
    metrics_df
):

    metrics_df.to_csv(
        HOURLY_METRICS_FILE,
        index=False
    )

    print(
        f"\nHourly GRU metrics saved to:\n"
        f"{HOURLY_METRICS_FILE}"
    )


# ============================================================
# CREATE MAE PLOT
# ============================================================

def create_mae_plot(
    metrics_df
):

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        metrics_df["forecast_hour"],
        metrics_df["mae"],
        marker="o",
        linewidth=2
    )

    plt.xlabel(
        "Forecast Horizon (Hour)"
    )

    plt.ylabel(
        "MAE"
    )

    plt.title(
        "GRU MAE by Forecast Horizon"
    )

    plt.xticks(
        range(
            1,
            FORECAST_HORIZON + 1
        )
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        MAE_PLOT,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"GRU MAE plot saved to:\n"
        f"{MAE_PLOT}"
    )


# ============================================================
# CREATE RMSE PLOT
# ============================================================

def create_rmse_plot(
    metrics_df
):

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        metrics_df["forecast_hour"],
        metrics_df["rmse"],
        marker="o",
        linewidth=2
    )

    plt.xlabel(
        "Forecast Horizon (Hour)"
    )

    plt.ylabel(
        "RMSE"
    )

    plt.title(
        "GRU RMSE by Forecast Horizon"
    )

    plt.xticks(
        range(
            1,
            FORECAST_HORIZON + 1
        )
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        RMSE_PLOT,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"GRU RMSE plot saved to:\n"
        f"{RMSE_PLOT}"
    )


# ============================================================
# CREATE MAPE PLOT
# ============================================================

def create_mape_plot(
    metrics_df
):

    plt.figure(
        figsize=(10, 6)
    )

    plt.plot(
        metrics_df["forecast_hour"],
        metrics_df["mape_percent"],
        marker="o",
        linewidth=2
    )

    plt.xlabel(
        "Forecast Horizon (Hour)"
    )

    plt.ylabel(
        "MAPE (%)"
    )

    plt.title(
        "GRU MAPE by Forecast Horizon"
    )

    plt.xticks(
        range(
            1,
            FORECAST_HORIZON + 1
        )
    )

    plt.grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        MAPE_PLOT,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"GRU MAPE plot saved to:\n"
        f"{MAPE_PLOT}"
    )


# ============================================================
# CREATE COMBINED PLOT
# ============================================================

def create_combined_plot(
    metrics_df
):

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(11, 14)
    )

    # --------------------------------------------------------
    # MAE
    # --------------------------------------------------------

    axes[0].plot(
        metrics_df["forecast_hour"],
        metrics_df["mae"],
        marker="o",
        linewidth=2
    )

    axes[0].set_title(
        "GRU MAE by Forecast Horizon"
    )

    axes[0].set_xlabel(
        "Forecast Horizon (Hour)"
    )

    axes[0].set_ylabel(
        "MAE"
    )

    axes[0].set_xticks(
        range(
            1,
            FORECAST_HORIZON + 1
        )
    )

    axes[0].grid(
        True,
        alpha=0.3
    )

    # --------------------------------------------------------
    # RMSE
    # --------------------------------------------------------

    axes[1].plot(
        metrics_df["forecast_hour"],
        metrics_df["rmse"],
        marker="o",
        linewidth=2
    )

    axes[1].set_title(
        "GRU RMSE by Forecast Horizon"
    )

    axes[1].set_xlabel(
        "Forecast Horizon (Hour)"
    )

    axes[1].set_ylabel(
        "RMSE"
    )

    axes[1].set_xticks(
        range(
            1,
            FORECAST_HORIZON + 1
        )
    )

    axes[1].grid(
        True,
        alpha=0.3
    )

    # --------------------------------------------------------
    # MAPE
    # --------------------------------------------------------

    axes[2].plot(
        metrics_df["forecast_hour"],
        metrics_df["mape_percent"],
        marker="o",
        linewidth=2
    )

    axes[2].set_title(
        "GRU MAPE by Forecast Horizon"
    )

    axes[2].set_xlabel(
        "Forecast Horizon (Hour)"
    )

    axes[2].set_ylabel(
        "MAPE (%)"
    )

    axes[2].set_xticks(
        range(
            1,
            FORECAST_HORIZON + 1
        )
    )

    axes[2].grid(
        True,
        alpha=0.3
    )

    plt.tight_layout()

    plt.savefig(
        ALL_METRICS_PLOT,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Combined GRU metrics plot saved to:\n"
        f"{ALL_METRICS_PLOT}"
    )


# ============================================================
# BEST / WORST HORIZON ANALYSIS
# ============================================================

def analyze_best_worst(
    metrics_df
):

    best_mae_row = metrics_df.loc[
        metrics_df["mae"].idxmin()
    ]

    worst_mae_row = metrics_df.loc[
        metrics_df["mae"].idxmax()
    ]

    best_rmse_row = metrics_df.loc[
        metrics_df["rmse"].idxmin()
    ]

    worst_rmse_row = metrics_df.loc[
        metrics_df["rmse"].idxmax()
    ]

    best_mape_row = metrics_df.loc[
        metrics_df["mape_percent"].idxmin()
    ]

    worst_mape_row = metrics_df.loc[
        metrics_df["mape_percent"].idxmax()
    ]

    return {
        "best_mae": best_mae_row,
        "worst_mae": worst_mae_row,
        "best_rmse": best_rmse_row,
        "worst_rmse": worst_rmse_row,
        "best_mape": best_mape_row,
        "worst_mape": worst_mape_row
    }


# ============================================================
# SAVE SUMMARY
# ============================================================

def save_summary(
    metrics_df,
    best_worst
):

    # --------------------------------------------------------
    # Average metrics across 24 horizons
    # --------------------------------------------------------

    average_mae = (
        metrics_df["mae"].mean()
    )

    average_rmse = (
        metrics_df["rmse"].mean()
    )

    average_mape = (
        metrics_df["mape_percent"].mean()
    )

    average_accuracy = (
        100 - average_mape
    )

    # --------------------------------------------------------
    # Write report
    # --------------------------------------------------------

    with open(
        SUMMARY_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            "GRU ELECTRICITY DEMAND FORECAST ANALYSIS\n"
        )

        file.write(
            "=" * 70 + "\n\n"
        )

        file.write(
            "Model: Best GRU checkpoint\n"
        )

        file.write(
            "Forecast Horizon: 24 hours\n"
        )

        file.write(
            "Test predictions analyzed: "
            f"{len(metrics_df)} forecast horizons\n\n"
        )

        file.write(
            "AVERAGE PERFORMANCE ACROSS 24 HORIZONS\n"
        )

        file.write(
            "-" * 70 + "\n"
        )

        file.write(
            f"Average MAE  : "
            f"{average_mae:.4f}\n"
        )

        file.write(
            f"Average RMSE : "
            f"{average_rmse:.4f}\n"
        )

        file.write(
            f"Average MAPE : "
            f"{average_mape:.4f}%\n"
        )

        file.write(
            f"Forecast Accuracy (100 - MAPE): "
            f"{average_accuracy:.4f}%\n\n"
        )

        # ----------------------------------------------------
        # Best / Worst
        # ----------------------------------------------------

        file.write(
            "BEST / WORST FORECAST HORIZONS\n"
        )

        file.write(
            "-" * 70 + "\n"
        )

        file.write(
            f"Best MAE  : Hour "
            f"{int(best_worst['best_mae']['forecast_hour'])} "
            f"("
            f"{best_worst['best_mae']['mae']:.4f}"
            f")\n"
        )

        file.write(
            f"Worst MAE : Hour "
            f"{int(best_worst['worst_mae']['forecast_hour'])} "
            f"("
            f"{best_worst['worst_mae']['mae']:.4f}"
            f")\n\n"
        )

        file.write(
            f"Best RMSE  : Hour "
            f"{int(best_worst['best_rmse']['forecast_hour'])} "
            f"("
            f"{best_worst['best_rmse']['rmse']:.4f}"
            f")\n"
        )

        file.write(
            f"Worst RMSE : Hour "
            f"{int(best_worst['worst_rmse']['forecast_hour'])} "
            f"("
            f"{best_worst['worst_rmse']['rmse']:.4f}"
            f")\n\n"
        )

        file.write(
            f"Best MAPE  : Hour "
            f"{int(best_worst['best_mape']['forecast_hour'])} "
            f"("
            f"{best_worst['best_mape']['mape_percent']:.4f}%"
            f")\n"
        )

        file.write(
            f"Worst MAPE : Hour "
            f"{int(best_worst['worst_mape']['forecast_hour'])} "
            f"("
            f"{best_worst['worst_mape']['mape_percent']:.4f}%"
            f")\n\n"
        )

        # ----------------------------------------------------
        # Full table
        # ----------------------------------------------------

        file.write(
            "HOURLY METRICS\n"
        )

        file.write(
            "-" * 70 + "\n"
        )

        file.write(
            metrics_df.to_string(
                index=False
            )
        )

    print(
        f"\nGRU summary report saved to:\n"
        f"{SUMMARY_FILE}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")

    print("=" * 70)
    print("GRU ELECTRICITY DEMAND FORECAST ANALYSIS")
    print("=" * 70)

    # --------------------------------------------------------
    # Ensure output directory exists
    # --------------------------------------------------------

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Load predictions
    # --------------------------------------------------------

    y_true, y_pred = load_predictions()

    # --------------------------------------------------------
    # Validate dimensions
    # --------------------------------------------------------

    if y_true.ndim != 2:

        raise ValueError(
            f"Expected y_true to be 2D, "
            f"got {y_true.shape}"
        )

    if y_pred.ndim != 2:

        raise ValueError(
            f"Expected y_pred to be 2D, "
            f"got {y_pred.shape}"
        )

    if y_true.shape != y_pred.shape:

        raise ValueError(
            f"Prediction shape mismatch:\n"
            f"y_true: {y_true.shape}\n"
            f"y_pred: {y_pred.shape}"
        )

    if y_true.shape[1] != FORECAST_HORIZON:

        raise ValueError(
            f"Expected {FORECAST_HORIZON} "
            f"forecast horizons, "
            f"but found {y_true.shape[1]}"
        )

    # --------------------------------------------------------
    # Calculate hourly metrics
    # --------------------------------------------------------

    metrics_df = calculate_hourly_metrics(
        y_true,
        y_pred
    )

    # --------------------------------------------------------
    # Display
    # --------------------------------------------------------

    display_metrics(
        metrics_df
    )

    # --------------------------------------------------------
    # Save CSV
    # --------------------------------------------------------

    save_metrics_csv(
        metrics_df
    )

    # --------------------------------------------------------
    # Generate plots
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("GENERATING GRU VISUALIZATIONS")
    print("=" * 70)

    create_mae_plot(
        metrics_df
    )

    create_rmse_plot(
        metrics_df
    )

    create_mape_plot(
        metrics_df
    )

    create_combined_plot(
        metrics_df
    )

    # --------------------------------------------------------
    # Best / worst analysis
    # --------------------------------------------------------

    best_worst = analyze_best_worst(
        metrics_df
    )

    # --------------------------------------------------------
    # Save summary
    # --------------------------------------------------------

    save_summary(
        metrics_df,
        best_worst
    )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("GRU FORECAST ANALYSIS COMPLETED")
    print("=" * 70)

    print("\nGenerated files:")

    print(
        f"1. {HOURLY_METRICS_FILE}"
    )

    print(
        f"2. {SUMMARY_FILE}"
    )

    print(
        f"3. {MAE_PLOT}"
    )

    print(
        f"4. {RMSE_PLOT}"
    )

    print(
        f"5. {MAPE_PLOT}"
    )

    print(
        f"6. {ALL_METRICS_PLOT}"
    )

    print("\nDone.")


if __name__ == "__main__":
    main()