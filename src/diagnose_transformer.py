import os
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# PATHS
# ============================================================

BASE_DIR = r"D:\electricity-forecasting"

PREDICTIONS_FILE = os.path.join(
    BASE_DIR,
    "outputs",
    "evaluation",
    "transformer_test_predictions.npz"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "evaluation",
    "transformer_diagnostics"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("TRANSFORMER DIAGNOSTIC ANALYSIS")
print("=" * 70)

print("\nLoading predictions...")

data = np.load(PREDICTIONS_FILE)

print("\nAvailable arrays:")
for key in data.files:
    print(f"  {key}: {data[key].shape}")


# Try common names used by the recovery script
# ============================================================
# LOAD ACTUAL VALUES AND PREDICTIONS
# ============================================================

if "y_true" in data:
    y_actual = data["y_true"]
elif "y_test" in data:
    y_actual = data["y_test"]
elif "actual" in data:
    y_actual = data["actual"]
else:
    raise KeyError(
        "Could not find actual values. Available arrays: "
        + str(data.files)
    )


if "y_pred" in data:
    y_pred = data["y_pred"]
elif "predictions" in data:
    y_pred = data["predictions"]
elif "predicted" in data:
    y_pred = data["predicted"]
else:
    raise KeyError(
        "Could not find predictions. Available arrays: "
        + str(data.files)
    )


print(f"\nActual shape     : {y_actual.shape}")
print(f"Predicted shape  : {y_pred.shape}")


# ============================================================
# BASIC STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("1. BASIC DISTRIBUTION ANALYSIS")
print("=" * 70)

actual_mean = np.mean(y_actual)
actual_std = np.std(y_actual)
actual_min = np.min(y_actual)
actual_max = np.max(y_actual)

pred_mean = np.mean(y_pred)
pred_std = np.std(y_pred)
pred_min = np.min(y_pred)
pred_max = np.max(y_pred)

print("\nACTUAL LOAD")
print(f"Mean       : {actual_mean:.4f}")
print(f"Std        : {actual_std:.4f}")
print(f"Minimum    : {actual_min:.4f}")
print(f"Maximum    : {actual_max:.4f}")

print("\nTRANSFORMER PREDICTIONS")
print(f"Mean       : {pred_mean:.4f}")
print(f"Std        : {pred_std:.4f}")
print(f"Minimum    : {pred_min:.4f}")
print(f"Maximum    : {pred_max:.4f}")

std_ratio = pred_std / actual_std if actual_std != 0 else 0

print("\nPrediction / Actual standard deviation ratio:")
print(f"{std_ratio:.4f}")


# ============================================================
# CONSTANT-PREDICTION CHECK
# ============================================================

print("\n" + "=" * 70)
print("2. PREDICTION COLLAPSE CHECK")
print("=" * 70)

if std_ratio < 0.10:
    status = "SEVERE COLLAPSE"
elif std_ratio < 0.25:
    status = "STRONG COLLAPSE"
elif std_ratio < 0.50:
    status = "MODERATE UNDER-VARIATION"
else:
    status = "NORMAL VARIATION"

print(f"\nStatus: {status}")

print(
    f"\nThe Transformer prediction standard deviation is "
    f"{std_ratio * 100:.2f}% of the actual standard deviation."
)


# ============================================================
# FIRST TEST SAMPLE
# ============================================================

print("\n" + "=" * 70)
print("3. FIRST 24-HOUR SAMPLE")
print("=" * 70)

print("\nHour     Actual       Predicted       Error")
print("-" * 50)

for i in range(min(24, y_actual.shape[1])):
    actual = y_actual[0, i]
    pred = y_pred[0, i]
    error = pred - actual

    print(
        f"{i+1:02d}       "
        f"{actual:8.2f}     "
        f"{pred:8.2f}       "
        f"{error:8.2f}"
    )


# ============================================================
# HORIZON-WISE MAE
# ============================================================

print("\n" + "=" * 70)
print("4. HORIZON-WISE ERROR")
print("=" * 70)

errors = np.abs(y_actual - y_pred)

horizon_mae = np.mean(errors, axis=0)

print("\nHour     MAE")
print("-" * 25)

for i, mae in enumerate(horizon_mae):
    print(f"{i+1:02d}       {mae:.4f}")


# ============================================================
# HORIZON-WISE STANDARD DEVIATION
# ============================================================

actual_horizon_std = np.std(y_actual, axis=0)
pred_horizon_std = np.std(y_pred, axis=0)

print("\n" + "=" * 70)
print("5. HORIZON-WISE VARIATION")
print("=" * 70)

print("\nHour     Actual STD     Predicted STD")
print("-" * 45)

for i in range(y_actual.shape[1]):
    print(
        f"{i+1:02d}       "
        f"{actual_horizon_std[i]:10.4f}     "
        f"{pred_horizon_std[i]:10.4f}"
    )


# ============================================================
# CORRELATION
# ============================================================

actual_flat = y_actual.flatten()
pred_flat = y_pred.flatten()

correlation = np.corrcoef(actual_flat, pred_flat)[0, 1]

print("\n" + "=" * 70)
print("6. CORRELATION")
print("=" * 70)

print(f"\nActual vs predicted correlation: {correlation:.4f}")


# ============================================================
# PLOT 1: FIRST 24-HOUR FORECAST
# ============================================================

hours = np.arange(1, 25)

plt.figure(figsize=(12, 6))

plt.plot(
    hours,
    y_actual[0],
    marker="o",
    label="Actual"
)

plt.plot(
    hours,
    y_pred[0],
    marker="x",
    label="Transformer"
)

plt.xlabel("Forecast Horizon (Hour)")
plt.ylabel("Electricity Load")

plt.title(
    "Transformer: First 24-Hour Forecast vs Actual"
)

plt.xticks(hours)
plt.legend()
plt.grid(True, alpha=0.3)

plot1 = os.path.join(
    OUTPUT_DIR,
    "first_24_hour_forecast.png"
)

plt.tight_layout()
plt.savefig(plot1, dpi=150)
plt.close()

print(f"\nSaved: {plot1}")


# ============================================================
# PLOT 2: HORIZON MAE
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    hours,
    horizon_mae,
    marker="o"
)

plt.xlabel("Forecast Horizon (Hour)")
plt.ylabel("MAE")

plt.title(
    "Transformer Horizon-wise MAE"
)

plt.xticks(hours)
plt.grid(True, alpha=0.3)

plot2 = os.path.join(
    OUTPUT_DIR,
    "horizon_mae.png"
)

plt.tight_layout()
plt.savefig(plot2, dpi=150)
plt.close()

print(f"Saved: {plot2}")


# ============================================================
# PLOT 3: ACTUAL VS PREDICTED DISTRIBUTION
# ============================================================

plt.figure(figsize=(10, 6))

plt.hist(
    actual_flat,
    bins=50,
    alpha=0.6,
    label="Actual"
)

plt.hist(
    pred_flat,
    bins=50,
    alpha=0.6,
    label="Transformer"
)

plt.xlabel("Electricity Load")
plt.ylabel("Frequency")

plt.title(
    "Actual vs Transformer Prediction Distribution"
)

plt.legend()
plt.grid(True, alpha=0.3)

plot3 = os.path.join(
    OUTPUT_DIR,
    "prediction_distribution.png"
)

plt.tight_layout()
plt.savefig(plot3, dpi=150)
plt.close()

print(f"Saved: {plot3}")


# ============================================================
# PLOT 4: SCATTER ACTUAL VS PREDICTED
# ============================================================

# Use a subset if necessary
sample_size = min(10000, len(actual_flat))

indices = np.linspace(
    0,
    len(actual_flat) - 1,
    sample_size,
    dtype=int
)

plt.figure(figsize=(8, 8))

plt.scatter(
    actual_flat[indices],
    pred_flat[indices],
    alpha=0.25,
    s=10
)

min_value = min(
    actual_flat.min(),
    pred_flat.min()
)

max_value = max(
    actual_flat.max(),
    pred_flat.max()
)

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    linestyle="--",
    label="Perfect Prediction"
)

plt.xlabel("Actual Load")
plt.ylabel("Predicted Load")

plt.title(
    "Transformer: Actual vs Predicted"
)

plt.legend()
plt.grid(True, alpha=0.3)

plot4 = os.path.join(
    OUTPUT_DIR,
    "actual_vs_predicted.png"
)

plt.tight_layout()
plt.savefig(plot4, dpi=150)
plt.close()

print(f"Saved: {plot4}")


# ============================================================
# SAVE DIAGNOSTIC REPORT
# ============================================================

report_file = os.path.join(
    OUTPUT_DIR,
    "transformer_diagnostic_report.txt"
)

with open(report_file, "w") as f:

    f.write("TRANSFORMER DIAGNOSTIC REPORT\n")
    f.write("=" * 70 + "\n\n")

    f.write("ACTUAL LOAD\n")
    f.write(f"Mean: {actual_mean:.6f}\n")
    f.write(f"Std: {actual_std:.6f}\n")
    f.write(f"Min: {actual_min:.6f}\n")
    f.write(f"Max: {actual_max:.6f}\n\n")

    f.write("TRANSFORMER PREDICTIONS\n")
    f.write(f"Mean: {pred_mean:.6f}\n")
    f.write(f"Std: {pred_std:.6f}\n")
    f.write(f"Min: {pred_min:.6f}\n")
    f.write(f"Max: {pred_max:.6f}\n\n")

    f.write(
        f"STD RATIO: {std_ratio:.6f}\n"
    )

    f.write(
        f"STATUS: {status}\n\n"
    )

    f.write(
        f"CORRELATION: {correlation:.6f}\n\n"
    )

    f.write("HORIZON MAE\n")
    f.write("-" * 30 + "\n")

    for i, mae in enumerate(horizon_mae):
        f.write(
            f"Hour {i+1:02d}: {mae:.6f}\n"
        )


print(f"Saved: {report_file}")


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("DIAGNOSTIC SUMMARY")
print("=" * 70)

print(f"""
Actual mean              : {actual_mean:.4f}
Actual standard deviation: {actual_std:.4f}

Prediction mean          : {pred_mean:.4f}
Prediction standard dev. : {pred_std:.4f}

STD ratio                : {std_ratio:.4f}
Correlation              : {correlation:.4f}

Diagnosis                : {status}
""")

print("=" * 70)
print("DIAGNOSTIC ANALYSIS COMPLETED")
print("=" * 70)