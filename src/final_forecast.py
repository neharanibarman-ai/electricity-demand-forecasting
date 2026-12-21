"""
Final 24-Hour Electricity Demand Forecast
------------------------------------------

Final Model:
    LSTM

Input:
    168 hours / 7 days

Output:
    24-hour electricity demand forecast

Feature dataset:
    dataset/processed/features.csv

Model features:
    47 predictive features

Metadata columns excluded:
    DATETIME
    ZONEID
    SOURCE_TASK
"""

import os
import json
import joblib
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf


# ============================================================
# 1. CONFIGURATION
# ============================================================

warnings.filterwarnings("ignore")


BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


# ============================================================
# MODEL
# ============================================================

MODEL_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "models",
    "best_lstm.keras"
)


# ============================================================
# SCALERS
# ============================================================

FEATURE_SCALER_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "processed",
    "sequences",
    "feature_scaler.pkl"
)


TARGET_SCALER_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "processed",
    "sequences",
    "target_scaler.pkl"
)


# ============================================================
# FEATURE DATASET
# ============================================================

FEATURES_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "processed",
    "features.csv"
)


# ============================================================
# OUTPUT
# ============================================================

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "forecasts"
)


# ============================================================
# FORECAST CONFIGURATION
# ============================================================

LOOKBACK = 168

FORECAST_HORIZON = 24

EXPECTED_FEATURES = 47


# These are metadata columns, NOT model features.
METADATA_COLUMNS = [
    "DATETIME",
    "ZONEID",
    "SOURCE_TASK"
]


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# HEADER
# ============================================================

print("\n" + "=" * 70)

print(
    "FINAL ELECTRICITY DEMAND FORECAST"
)

print("=" * 70)


# ============================================================
# 2. CHECK REQUIRED FILES
# ============================================================

required_files = {

    "LSTM model":
        MODEL_PATH,

    "Feature scaler":
        FEATURE_SCALER_PATH,

    "Target scaler":
        TARGET_SCALER_PATH,

    "Feature dataset":
        FEATURES_PATH
}


for name, path in required_files.items():

    if not os.path.exists(path):

        raise FileNotFoundError(
            f"\n{name} not found:\n{path}"
        )

    print(
        f"[OK] {name}: {path}"
    )


# ============================================================
# 3. LOAD LSTM MODEL
# ============================================================

print(
    "\nLoading LSTM model..."
)


model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)


print(
    "[OK] LSTM model loaded"
)


print(
    f"[INFO] Model input shape : "
    f"{model.input_shape}"
)


print(
    f"[INFO] Model output shape: "
    f"{model.output_shape}"
)


# ============================================================
# 4. LOAD SCALERS
# ============================================================

print(
    "\nLoading scalers..."
)


feature_scaler = joblib.load(
    FEATURE_SCALER_PATH
)


target_scaler = joblib.load(
    TARGET_SCALER_PATH
)


print(
    "[OK] Feature scaler loaded"
)


print(
    "[OK] Target scaler loaded"
)


# ============================================================
# 5. LOAD FEATURE DATASET
# ============================================================

print(
    "\nLoading feature dataset..."
)


df = pd.read_csv(
    FEATURES_PATH
)


print(
    f"[INFO] Feature rows    : "
    f"{len(df):,}"
)


print(
    f"[INFO] Feature columns : "
    f"{len(df.columns)}"
)


# ============================================================
# 6. VERIFY REQUIRED METADATA COLUMNS
# ============================================================

print(
    "\nChecking metadata columns..."
)


for column in METADATA_COLUMNS:

    if column not in df.columns:

        raise ValueError(
            f"\nRequired metadata column "
            f"'{column}' not found in features.csv."
        )


print(
    "[OK] DATETIME column found"
)


print(
    "[OK] ZONEID column found"
)


print(
    "[OK] SOURCE_TASK column found"
)


# ============================================================
# 7. PARSE DATETIME
# ============================================================

print(
    "\nProcessing DATETIME..."
)


df["DATETIME"] = pd.to_datetime(
    df["DATETIME"],
    errors="coerce"
)


invalid_datetime = (
    df["DATETIME"]
    .isna()
    .sum()
)


if invalid_datetime > 0:

    raise ValueError(

        "\nInvalid DATETIME values found!\n"

        f"Invalid rows: "
        f"{invalid_datetime}"
    )


print(
    "[OK] DATETIME parsed successfully"
)


# ============================================================
# 8. SORT BY DATETIME
# ============================================================

df = df.sort_values(
    "DATETIME"
).reset_index(
    drop=True
)


print(
    "[OK] Dataset sorted chronologically"
)


print(
    f"Start datetime: "
    f"{df['DATETIME'].iloc[0]}"
)


print(
    f"End datetime: "
    f"{df['DATETIME'].iloc[-1]}"
)


# ============================================================
# 9. IDENTIFY MODEL FEATURES
# ============================================================

print(
    "\nDetermining model features..."
)


feature_columns = [

    column

    for column in df.columns

    if column not in METADATA_COLUMNS

]


print(
    f"Number of model features: "
    f"{len(feature_columns)}"
)


# ============================================================
# 10. VERIFY FEATURE COUNT
# ============================================================

if len(feature_columns) != EXPECTED_FEATURES:

    raise ValueError(

        "\nFeature count mismatch!\n\n"

        f"Expected: "
        f"{EXPECTED_FEATURES}\n"

        f"Found: "
        f"{len(feature_columns)}\n\n"

        "Detected model features:\n"

        + "\n".join(
            feature_columns
        )
    )


print(
    f"[OK] Exactly "
    f"{EXPECTED_FEATURES} model features detected"
)


# ============================================================
# 11. DISPLAY FEATURES
# ============================================================

print(
    "\nModel features:"
)


for index, feature in enumerate(
    feature_columns,
    start=1
):

    print(
        f"{index:02d}. {feature}"
    )


# ============================================================
# 12. VERIFY FEATURE SCALER
# ============================================================

if hasattr(
    feature_scaler,
    "n_features_in_"
):

    scaler_feature_count = (
        feature_scaler.n_features_in_
    )

    print(
        "\nFeature scaler expects: "
        f"{scaler_feature_count}"
    )

    if (
        scaler_feature_count
        != EXPECTED_FEATURES
    ):

        raise ValueError(

            "\nFeature scaler mismatch!\n"

            f"Expected: "
            f"{EXPECTED_FEATURES}\n"

            f"Scaler expects: "
            f"{scaler_feature_count}"
        )


print(
    "[OK] Feature scaler matches "
    "47 model features"
)


# ============================================================
# 13. VERIFY TARGET SCALER
# ============================================================

if hasattr(
    target_scaler,
    "n_features_in_"
):

    target_feature_count = (
        target_scaler.n_features_in_
    )

    print(
        f"Target scaler expects: "
        f"{target_feature_count}"
    )

    if target_feature_count != 1:

        raise ValueError(

            "\nTarget scaler should contain "
            "one target feature."
        )


print(
    "[OK] Target scaler verified"
)


# ============================================================
# 14. VERIFY DATA SIZE
# ============================================================

if len(df) < LOOKBACK:

    raise ValueError(

        "\nNot enough historical data!\n"

        f"Required: "
        f"{LOOKBACK} rows\n"

        f"Available: "
        f"{len(df)} rows"
    )


# ============================================================
# 15. CHECK FEATURE MISSING VALUES
# ============================================================

print(
    "\nChecking missing values..."
)


missing_values = (

    df[
        feature_columns
    ]
    .isnull()
    .sum()

)


missing_columns = (
    missing_values[
        missing_values > 0
    ]
)


if len(missing_columns) > 0:

    raise ValueError(

        "\nMissing feature values found:\n\n"

        + missing_columns.to_string()
    )


print(
    "[OK] No missing feature values"
)


# ============================================================
# 16. SELECT LATEST 168 HOURS
# ============================================================

print(
    f"\nSelecting latest "
    f"{LOOKBACK}-hour window..."
)


latest_data = df.tail(
    LOOKBACK
).copy()


print(
    "[OK] Latest historical window selected"
)


print(
    f"Historical start: "
    f"{latest_data['DATETIME'].iloc[0]}"
)


print(
    f"Historical end: "
    f"{latest_data['DATETIME'].iloc[-1]}"
)


# ============================================================
# 17. CHECK TIMESTAMP CONTINUITY
# ============================================================

print(
    "\nChecking hourly continuity..."
)


timestamp_diff = (

    latest_data[
        "DATETIME"
    ]
    .diff()
    .dropna()

)


expected_interval = pd.Timedelta(
    hours=1
)


if not (
    timestamp_diff
    == expected_interval
).all():

    invalid_intervals = (
        timestamp_diff[
            timestamp_diff
            != expected_interval
        ]
    )

    raise ValueError(

        "\nTimestamp continuity problem "
        "detected in latest 168 hours.\n\n"

        f"Unexpected intervals:\n"
        f"{invalid_intervals.head(10)}"
    )


print(
    "[OK] Latest 168 hours are continuous"
)


# ============================================================
# 18. GET FORECAST ORIGIN
# ============================================================

forecast_origin = (

    latest_data[
        "DATETIME"
    ].iloc[-1]

)


forecast_start = (

    forecast_origin
    + pd.Timedelta(
        hours=1
    )

)


forecast_end = (

    forecast_origin
    + pd.Timedelta(
        hours=FORECAST_HORIZON
    )

)


print(
    "\nForecast information:"
)


print(
    f"Last historical timestamp : "
    f"{forecast_origin}"
)


print(
    f"Forecast starts           : "
    f"{forecast_start}"
)


print(
    f"Forecast ends             : "
    f"{forecast_end}"
)


# ============================================================
# 19. PREPARE FEATURE MATRIX
# ============================================================

print(
    "\nPreparing model input..."
)


X_latest = (

    latest_data[
        feature_columns
    ]
    .values
    .astype(
        np.float32
    )

)


print(
    f"Input matrix shape: "
    f"{X_latest.shape}"
)


expected_feature_shape = (

    LOOKBACK,
    EXPECTED_FEATURES

)


if X_latest.shape != expected_feature_shape:

    raise ValueError(

        "\nUnexpected input matrix shape!\n"

        f"Expected: "
        f"{expected_feature_shape}\n"

        f"Found: "
        f"{X_latest.shape}"
    )


# ============================================================
# 20. SCALE FEATURES
# ============================================================

print(
    "\nScaling features..."
)


X_scaled = (

    feature_scaler
    .transform(
        X_latest
    )
    .astype(
        np.float32
    )

)


print(
    "[OK] Features scaled"
)


# ============================================================
# 21. ADD BATCH DIMENSION
# ============================================================

X_input = np.expand_dims(

    X_scaled,

    axis=0

)


print(
    f"Final model input shape: "
    f"{X_input.shape}"
)


expected_model_shape = (

    1,
    LOOKBACK,
    EXPECTED_FEATURES

)


if X_input.shape != expected_model_shape:

    raise ValueError(

        "\nModel input shape mismatch!\n"

        f"Expected: "
        f"{expected_model_shape}\n"

        f"Found: "
        f"{X_input.shape}"
    )


print(
    "[OK] Model input shape verified"
)


# ============================================================
# 22. GENERATE FORECAST
# ============================================================

print(
    "\nGenerating 24-hour forecast..."
)


prediction_scaled = model.predict(

    X_input,

    verbose=0

)


prediction_scaled = np.asarray(
    prediction_scaled
)


print(
    f"[OK] Raw prediction shape: "
    f"{prediction_scaled.shape}"
)


# ============================================================
# 23. NORMALIZE PREDICTION SHAPE
# ============================================================

if prediction_scaled.ndim == 2:

    if prediction_scaled.shape[0] != 1:

        raise ValueError(
            "Unexpected prediction batch size."
        )

    prediction_scaled = (
        prediction_scaled[0]
    )


elif prediction_scaled.ndim == 1:

    pass


else:

    raise ValueError(

        "\nUnexpected prediction shape:\n"

        f"{prediction_scaled.shape}"
    )


# ============================================================
# 24. VERIFY FORECAST HORIZON
# ============================================================

if len(
    prediction_scaled
) != FORECAST_HORIZON:

    raise ValueError(

        "\nIncorrect forecast horizon!\n"

        f"Expected: "
        f"{FORECAST_HORIZON}\n"

        f"Received: "
        f"{len(prediction_scaled)}"
    )


print(
    "[OK] 24 forecast values generated"
)


# ============================================================
# 25. INVERSE TRANSFORM
# ============================================================

print(
    "\nConverting forecast to original LOAD scale..."
)


prediction_original = (

    target_scaler
    .inverse_transform(

        prediction_scaled.reshape(
            -1,
            1
        )

    )
    .flatten()

)


# ============================================================
# 26. SANITY CHECK
# ============================================================

if np.isnan(
    prediction_original
).any():

    raise ValueError(
        "NaN values found in forecast."
    )


if np.isinf(
    prediction_original
).any():

    raise ValueError(
        "Infinite values found in forecast."
    )


print(
    "[OK] Forecast sanity check passed"
)


# ============================================================
# 27. CREATE FUTURE TIMESTAMPS
# ============================================================

forecast_timestamps = pd.date_range(

    start=forecast_start,

    periods=FORECAST_HORIZON,

    freq="h"

)


# ============================================================
# 28. CREATE FORECAST DATAFRAME
# ============================================================

forecast_df = pd.DataFrame({

    "HORIZON_HOUR":
        range(
            1,
            FORECAST_HORIZON + 1
        ),

    "DATETIME":
        forecast_timestamps,

    "FORECAST_LOAD":
        prediction_original

})


forecast_df[
    "FORECAST_LOAD"
] = (

    forecast_df[
        "FORECAST_LOAD"
    ]
    .round(4)

)


# ============================================================
# 29. SAVE FORECAST CSV
# ============================================================

forecast_csv_path = os.path.join(

    OUTPUT_DIR,

    "final_24h_forecast.csv"

)


forecast_df.to_csv(

    forecast_csv_path,

    index=False

)


print(
    "\n[OK] Forecast CSV saved:"
)


print(
    forecast_csv_path
)


# ============================================================
# 30. CALCULATE STATISTICS
# ============================================================

forecast_min = float(

    np.min(
        prediction_original
    )

)


forecast_max = float(

    np.max(
        prediction_original
    )

)


forecast_mean = float(

    np.mean(
        prediction_original
    )

)


forecast_std = float(

    np.std(
        prediction_original
    )

)


peak_index = int(

    np.argmax(
        prediction_original
    )

)


peak_load = float(

    prediction_original[
        peak_index
    ]

)


peak_timestamp = str(

    forecast_timestamps[
        peak_index
    ]

)


minimum_index = int(

    np.argmin(
        prediction_original
    )

)


minimum_load = float(

    prediction_original[
        minimum_index
    ]

)


minimum_timestamp = str(

    forecast_timestamps[
        minimum_index
    ]

)


# ============================================================
# 31. SAVE FORECAST PLOT
# ============================================================

plot_path = os.path.join(

    OUTPUT_DIR,

    "final_24h_forecast.png"

)


plt.figure(

    figsize=(14, 6)

)


plt.plot(

    forecast_df[
        "DATETIME"
    ],

    forecast_df[
        "FORECAST_LOAD"
    ],

    marker="o",

    linewidth=2

)


plt.title(

    "24-Hour Electricity Demand Forecast - LSTM"

)


plt.xlabel(
    "Forecast Time"
)


plt.ylabel(
    "Electricity Demand (LOAD)"
)


plt.xticks(
    rotation=45
)


plt.grid(
    True,
    alpha=0.3
)


plt.tight_layout()


plt.savefig(

    plot_path,

    dpi=300,

    bbox_inches="tight"

)


plt.close()


print(
    "[OK] Forecast plot saved:"
)


print(
    plot_path
)


# ============================================================
# 32. SAVE SUMMARY
# ============================================================

summary_path = os.path.join(

    OUTPUT_DIR,

    "forecast_summary.txt"

)


with open(

    summary_path,

    "w",

    encoding="utf-8"

) as f:

    f.write(
        "FINAL 24-HOUR ELECTRICITY "
        "DEMAND FORECAST\n"
    )

    f.write(
        "=" * 70 + "\n\n"
    )

    f.write(
        "Model: LSTM\n"
    )

    f.write(
        f"Lookback window: "
        f"{LOOKBACK} hours\n"
    )

    f.write(
        f"Forecast horizon: "
        f"{FORECAST_HORIZON} hours\n"
    )

    f.write(
        f"Input features: "
        f"{EXPECTED_FEATURES}\n\n"
    )

    f.write(
        f"Last historical timestamp: "
        f"{forecast_origin}\n"
    )

    f.write(
        f"Forecast start: "
        f"{forecast_start}\n"
    )

    f.write(
        f"Forecast end: "
        f"{forecast_end}\n\n"
    )

    f.write(
        "FORECAST STATISTICS\n"
    )

    f.write(
        "-" * 70 + "\n"
    )

    f.write(
        f"Minimum load: "
        f"{forecast_min:.4f}\n"
    )

    f.write(
        f"Minimum timestamp: "
        f"{minimum_timestamp}\n"
    )

    f.write(
        f"Maximum load: "
        f"{forecast_max:.4f}\n"
    )

    f.write(
        f"Mean load: "
        f"{forecast_mean:.4f}\n"
    )

    f.write(
        f"Standard deviation: "
        f"{forecast_std:.4f}\n"
    )

    f.write(
        f"Peak demand: "
        f"{peak_load:.4f}\n"
    )

    f.write(
        f"Peak timestamp: "
        f"{peak_timestamp}\n\n"
    )

    f.write(
        "24-HOUR FORECAST\n"
    )

    f.write(
        "-" * 70 + "\n"
    )

    for _, row in forecast_df.iterrows():

        f.write(

            f"Hour "
            f"{int(row['HORIZON_HOUR']):02d} | "

            f"{row['DATETIME']} | "

            f"{row['FORECAST_LOAD']:.4f}\n"

        )


print(
    "[OK] Forecast summary saved:"
)


print(
    summary_path
)


# ============================================================
# 33. SAVE METADATA
# ============================================================

metadata = {

    "project":
        "Multi-Horizon Electricity Demand "
        "Forecasting Using Deep Learning",

    "model":
        "LSTM",

    "model_file":
        MODEL_PATH,

    "lookback_hours":
        LOOKBACK,

    "forecast_horizon_hours":
        FORECAST_HORIZON,

    "number_of_features":
        EXPECTED_FEATURES,

    "feature_columns":
        feature_columns,

    "excluded_metadata_columns":
        METADATA_COLUMNS,

    "forecast_origin":
        str(
            forecast_origin
        ),

    "forecast_start":
        str(
            forecast_start
        ),

    "forecast_end":
        str(
            forecast_end
        ),

    "forecast_min":
        forecast_min,

    "forecast_max":
        forecast_max,

    "forecast_mean":
        forecast_mean,

    "forecast_std":
        forecast_std,

    "peak_demand":
        peak_load,

    "peak_demand_timestamp":
        peak_timestamp,

    "minimum_demand":
        minimum_load,

    "minimum_demand_timestamp":
        minimum_timestamp,

    "tensorflow_version":
        tf.__version__,

    "input_shape":
        list(
            X_input.shape
        ),

    "output_shape":
        list(
            prediction_original.shape
        )

}


metadata_path = os.path.join(

    OUTPUT_DIR,

    "forecast_metadata.json"

)


with open(

    metadata_path,

    "w",

    encoding="utf-8"

) as f:

    json.dump(

        metadata,

        f,

        indent=4

    )


print(
    "[OK] Forecast metadata saved:"
)


print(
    metadata_path
)


# ============================================================
# 34. DISPLAY FINAL FORECAST
# ============================================================

print(
    "\n" + "=" * 70
)


print(
    "24-HOUR FORECAST"
)


print(
    "=" * 70
)


print(

    forecast_df.to_string(
        index=False
    )

)


print(
    "\n" + "=" * 70
)


print(
    f"Peak demand : "
    f"{peak_load:.4f}"
)


print(
    f"Peak time   : "
    f"{peak_timestamp}"
)


print(
    f"Minimum     : "
    f"{minimum_load:.4f}"
)


print(
    f"Minimum time: "
    f"{minimum_timestamp}"
)


print(
    f"Mean demand : "
    f"{forecast_mean:.4f}"
)


print(
    f"Maximum     : "
    f"{forecast_max:.4f}"
)


print(
    "=" * 70
)


print(
    "\nForecast generation completed successfully."
)


print(
    "\nGenerated files:"
)


print(
    f"1. {forecast_csv_path}"
)


print(
    f"2. {plot_path}"
)


print(
    f"3. {summary_path}"
)


print(
    f"4. {metadata_path}"
)


print(
    f"\nOutput directory:\n"
    f"{OUTPUT_DIR}"
)


print(
    "\nNext step: FastAPI backend + React frontend."
)