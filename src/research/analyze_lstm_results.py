
from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results" / "research" / "lstm"
OUTPUT_DIR = ROOT / "results" / "research" / "analysis" / "lstm"

EXPERIMENTS = [
    ("E0", "No weather", None),
    ("E1", "Historical weather", None),
    ("E2", "Actual future weather (oracle)", None),
    ("E3_U0", "Future weather, U0", 0.0),
    ("E3_U0.5", "Future weather, U0.5", 0.5),
    ("E3_U1", "Future weather, U1", 1.0),
    ("E3_U2", "Future weather, U2", 2.0),
    ("E3_U3", "Future weather, U3", 3.0),
]

# Forecast lead hours to inspect.
LEAD_HOURS = [1, 6, 12, 24]

# Window metrics aggregate all lead times from hour 1 through h.
WINDOW_HOURS = [1, 6, 12, 24]

plt.rcParams.update({
    "figure.figsize": (10, 6),
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
    "figure.dpi": 120,
})


# ============================================================
# METRIC FUNCTIONS
# ============================================================

def calculate_metrics(y_true, y_pred):
    """Calculate standard regression metrics from aligned arrays."""

    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()

    if y_true.shape != y_pred.shape:
        raise ValueError("Actual and predicted values have different shapes.")

    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("NaN or infinite values found.")

    error = y_true - y_pred
    abs_error = np.abs(error)

    mae = float(np.mean(abs_error))
    rmse = float(np.sqrt(np.mean(error ** 2)))

    # MAPE is undefined when actual demand is zero.
    nonzero = np.abs(y_true) > 1e-12
    if np.any(nonzero):
        mape = float(
            np.mean(abs_error[nonzero] / np.abs(y_true[nonzero])) * 100
        )
    else:
        mape = np.nan

    # sMAPE, expressed as a percentage.
    denominator = np.abs(y_true) + np.abs(y_pred)
    valid = denominator > 1e-12

    if np.any(valid):
        smape = float(
            np.mean(
                2 * abs_error[valid] / denominator[valid]
            ) * 100
        )
    else:
        smape = 0.0

    ss_res = float(np.sum(error ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))

    r2 = (
        float(1 - ss_res / ss_tot)
        if ss_tot > 1e-12
        else np.nan
    )

    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE_percent": mape,
        "sMAPE_percent": smape,
        "R2": r2,
    }


# ============================================================
# LOAD AND VALIDATE EXPERIMENTS
# ============================================================

def load_experiments():
    loaded = {}

    for exp_id, label, uncertainty in EXPERIMENTS:
        folder = RESULTS_DIR / exp_id

        true_path = folder / "y_true.npy"
        pred_path = folder / "y_pred.npy"
        metrics_path = folder / "metrics.json"

        if not true_path.exists() or not pred_path.exists():
            warnings.warn(f"Skipping {exp_id}: prediction files missing.")
            continue

        if not metrics_path.exists():
            warnings.warn(f"{exp_id}: metrics.json is missing.")

        y_true = np.load(true_path, allow_pickle=False)
        y_pred = np.load(pred_path, allow_pickle=False)

        if y_true.shape != y_pred.shape:
            raise ValueError(
                f"{exp_id}: shape mismatch: "
                f"{y_true.shape} versus {y_pred.shape}"
            )

        if y_true.ndim != 2 or y_true.shape[1] != 24:
            raise ValueError(
                f"{exp_id}: expected (samples, 24), got {y_true.shape}"
            )

        if not np.isfinite(y_true).all():
            raise ValueError(f"{exp_id}: invalid actual values.")

        if not np.isfinite(y_pred).all():
            raise ValueError(f"{exp_id}: invalid predicted values.")

        saved_metrics = None
        if metrics_path.exists():
            try:
                with open(metrics_path, "r", encoding="utf-8") as f:
                    saved_metrics = json.load(f)
            except (json.JSONDecodeError, OSError) as exc:
                warnings.warn(f"{exp_id}: could not read JSON: {exc}")

        loaded[exp_id] = {
            "label": label,
            "uncertainty": uncertainty,
            "y_true": y_true,
            "y_pred": y_pred,
            "saved_metrics": saved_metrics,
        }

        print(
            f"Loaded {exp_id:8} | shape={y_true.shape} | "
            f"MAE={calculate_metrics(y_true, y_pred)['MAE']:.4f}"
        )

    if not loaded:
        raise RuntimeError("No valid experiment outputs were found.")

    return loaded


def validate_common_targets(loaded):
    """Check whether all experiments use identical test targets."""

    reference_id = next(iter(loaded))
    reference = loaded[reference_id]["y_true"]

    print("\nCOMMON TEST TARGET CHECK")
    print("-" * 55)

    for exp_id, item in loaded.items():
        identical = (
            item["y_true"].shape == reference.shape
            and np.array_equal(item["y_true"], reference)
        )
        print(f"{exp_id:8} | targets identical to {reference_id}: {identical}")

    return reference_id, reference


# ============================================================
# BUILD TABLES
# ============================================================

def build_overall_table(loaded):
    rows = []

    for exp_id, item in loaded.items():
        metrics = calculate_metrics(item["y_true"], item["y_pred"])

        rows.append({
            "experiment": exp_id,
            "condition": item["label"],
            "uncertainty_level": item["uncertainty"],
            "n_origins": item["y_true"].shape[0],
            **metrics,
        })

    return pd.DataFrame(rows)


def build_lead_table(loaded):
    """
    Metrics at an exact forecast lead:
    hour 1 = column 0, hour 6 = column 5, etc.
    """

    rows = []

    for exp_id, item in loaded.items():
        yt = item["y_true"]
        yp = item["y_pred"]

        for h in LEAD_HOURS:
            metrics = calculate_metrics(yt[:, h - 1], yp[:, h - 1])

            rows.append({
                "experiment": exp_id,
                "condition": item["label"],
                "uncertainty_level": item["uncertainty"],
                "lead_hour": h,
                **metrics,
            })

    return pd.DataFrame(rows)


def build_window_table(loaded):
    """
    Metrics aggregated across all forecast steps 1..h.
    For example, the 6-hour window contains columns 0 through 5.
    """

    rows = []

    for exp_id, item in loaded.items():
        yt = item["y_true"]
        yp = item["y_pred"]

        for h in WINDOW_HOURS:
            metrics = calculate_metrics(yt[:, :h], yp[:, :h])

            rows.append({
                "experiment": exp_id,
                "condition": item["label"],
                "uncertainty_level": item["uncertainty"],
                "window_hours": h,
                **metrics,
            })

    return pd.DataFrame(rows)


def build_degradation_table(overall):
    """Compare each uncertainty condition against E3_U0."""

    baseline_rows = overall[overall["experiment"] == "E3_U0"]

    if baseline_rows.empty:
        raise RuntimeError(
            "E3_U0 is missing. Cannot calculate uncertainty degradation."
        )

    baseline = baseline_rows.iloc[0]
    rows = []

    for _, row in overall.iterrows():
        if row["experiment"] not in {
            "E3_U0", "E3_U0.5", "E3_U1", "E3_U2", "E3_U3"
        }:
            continue

        result = {
            "experiment": row["experiment"],
            "condition": row["condition"],
            "uncertainty_level": row["uncertainty_level"],
        }

        for metric in ["MAE", "RMSE", "MAPE_percent", "sMAPE_percent"]:
            base_value = baseline[metric]
            current_value = row[metric]

            if pd.notna(base_value) and abs(base_value) > 1e-12:
                degradation = (
                    (current_value - base_value) / base_value
                ) * 100
            else:
                degradation = np.nan

            result[f"{metric}_degradation_percent"] = degradation

        rows.append(result)

    return pd.DataFrame(rows)


# ============================================================
# PLOTS
# ============================================================

def save_overall_comparison(overall):
    metrics = ["MAE", "RMSE", "MAPE_percent", "R2"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes = axes.ravel()

    for ax, metric in zip(axes, metrics):
        data = overall.dropna(subset=[metric])

        ax.bar(data["experiment"], data[metric])
        ax.set_title(metric.replace("_percent", " (%)"))
        ax.set_xlabel("Experiment")
        ax.tick_params(axis="x", rotation=35)

    fig.suptitle("LSTM Performance Across Experiments", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "overall_metric_comparison.png",
                bbox_inches="tight")
    plt.close(fig)


def save_uncertainty_plot(overall):
    subset = overall[
        overall["experiment"].isin(
            ["E3_U0", "E3_U0.5", "E3_U1", "E3_U2", "E3_U3"]
        )
    ].copy()

    subset = subset.dropna(subset=["uncertainty_level"])
    subset = subset.sort_values("uncertainty_level")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        ax.plot(
            subset["uncertainty_level"],
            subset[metric],
            marker="o",
        )
        ax.set_xlabel("Nominal synthetic uncertainty level")
        ax.set_ylabel(metric)
        ax.set_title(f"24-hour forecast: {metric} vs uncertainty")

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "uncertainty_vs_error.png",
                bbox_inches="tight")
    plt.close(fig)


def save_degradation_plot(degradation):
    subset = degradation.sort_values("uncertainty_level")

    fig, ax = plt.subplots(figsize=(9, 5))

    for metric in ["MAE", "RMSE"]:
        column = f"{metric}_degradation_percent"
        ax.plot(
            subset["uncertainty_level"],
            subset[column],
            marker="o",
            label=metric,
        )

    ax.axhline(0, linewidth=1)
    ax.set_xlabel("Nominal synthetic uncertainty level")
    ax.set_ylabel("Change relative to E3_U0 (%)")
    ax.set_title("Forecast Error Degradation Under Weather Uncertainty")
    ax.legend()

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "uncertainty_degradation.png",
                bbox_inches="tight")
    plt.close(fig)


def save_horizon_plot(lead_table):
    subset = lead_table[
        lead_table["experiment"].isin(
            ["E3_U0", "E3_U0.5", "E3_U1", "E3_U2", "E3_U3"]
        )
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        for exp_id, group in subset.groupby("experiment"):
            group = group.sort_values("lead_hour")
            ax.plot(
                group["lead_hour"],
                group[metric],
                marker="o",
                label=exp_id,
            )

        ax.set_xlabel("Exact forecast lead hour")
        ax.set_ylabel(metric)
        ax.set_xticks(LEAD_HOURS)
        ax.set_title(f"{metric} at selected forecast leads")
        ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "error_by_forecast_lead.png",
                bbox_inches="tight")
    plt.close(fig)


def save_actual_vs_predicted(loaded, reference_id, reference):
    """
    Plot the first 168 forecast origins for the first 24-hour
    lead sequence. This is a visualization sample, not a new test.
    """

    exp_ids = [
        exp_id for exp_id in ["E0", "E1", "E2", "E3_U0", "E3_U3"]
        if exp_id in loaded
    ]

    n_origins = min(168, len(reference))

    fig, axes = plt.subplots(
        len(exp_ids), 1,
        figsize=(14, 3 * len(exp_ids)),
        sharex=True,
    )

    if len(exp_ids) == 1:
        axes = [axes]

    for ax, exp_id in zip(axes, exp_ids):
        pred = loaded[exp_id]["y_pred"]

        ax.plot(
            reference[:n_origins, 0],
            label="Actual demand",
            linewidth=1.5,
        )
        ax.plot(
            pred[:n_origins, 0],
            label="Predicted demand",
            linewidth=1,
        )

        ax.set_title(f"{exp_id}: first forecast lead")
        ax.set_ylabel("Demand")
        ax.legend()

    axes[-1].set_xlabel("Test forecast origin (sample index)")

    fig.suptitle(
        f"Actual vs Predicted Demand (reference targets: {reference_id})",
        fontsize=14,
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "actual_vs_predicted_sample.png",
                bbox_inches="tight")
    plt.close(fig)


def save_residual_plot(loaded):
    selected = [
        exp_id for exp_id in ["E0", "E2", "E3_U0", "E3_U3"]
        if exp_id in loaded
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.ravel()

    for ax, exp_id in zip(axes, selected):
        residuals = (
            loaded[exp_id]["y_true"] - loaded[exp_id]["y_pred"]
        ).ravel()

        ax.hist(residuals, bins=50)
        ax.set_title(f"{exp_id}: residual distribution")
        ax.set_xlabel("Actual - predicted")
        ax.set_ylabel("Frequency")

    for ax in axes[len(selected):]:
        ax.set_visible(False)

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "residual_distributions.png",
                bbox_inches="tight")
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("AUTOMATED LSTM RESULTS ANALYSIS")
    print("=" * 65)
    print("Input :", RESULTS_DIR)
    print("Output:", OUTPUT_DIR)

    loaded = load_experiments()
    reference_id, reference = validate_common_targets(loaded)

    overall = build_overall_table(loaded)
    lead_table = build_lead_table(loaded)
    window_table = build_window_table(loaded)
    degradation = build_degradation_table(overall)

    # Save reproducible numerical results.
    overall.to_csv(OUTPUT_DIR / "overall_metrics.csv", index=False)
    lead_table.to_csv(OUTPUT_DIR / "exact_lead_metrics.csv", index=False)
    window_table.to_csv(OUTPUT_DIR / "forecast_window_metrics.csv", index=False)
    degradation.to_csv(
        OUTPUT_DIR / "uncertainty_degradation.csv", index=False
    )

    # Save a concise JSON summary.
    summary = {
        "project_root": str(ROOT),
        "experiments_loaded": list(loaded.keys()),
        "reference_target_experiment": reference_id,
        "test_target_shape": list(reference.shape),
        "lead_hours": LEAD_HOURS,
        "window_hours": WINDOW_HOURS,
        "metrics_recomputed_from": "y_true.npy and y_pred.npy",
        "note": (
            "Uncertainty levels are nominal synthetic perturbation "
            "conditions, not measured weather forecast error bounds."
        ),
    }

    with open(
        OUTPUT_DIR / "analysis_summary.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(summary, f, indent=2)

    # Create publication-ready diagnostic plots.
    save_overall_comparison(overall)
    save_uncertainty_plot(overall)
    save_degradation_plot(degradation)
    save_horizon_plot(lead_table)
    save_actual_vs_predicted(loaded, reference_id, reference)
    save_residual_plot(loaded)

    print("\nOVERALL METRICS")
    print("-" * 90)
    print(
        overall[
            ["experiment", "MAE", "RMSE", "MAPE_percent",
             "sMAPE_percent", "R2"]
        ].round(4).to_string(index=False)
    )

    print("\nUNCERTAINTY DEGRADATION RELATIVE TO E3_U0 (%)")
    print("-" * 90)
    display_columns = [
        "experiment",
        "MAE_degradation_percent",
        "RMSE_degradation_percent",
    ]
    print(degradation[display_columns].round(3).to_string(index=False))

    print("\nANALYSIS COMPLETE")
    print("Results saved to:", OUTPUT_DIR)
    print("\nGenerated files:")
    for path in sorted(OUTPUT_DIR.iterdir()):
        print(" -", path.name)


if __name__ == "__main__":
    main()
