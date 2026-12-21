from fastapi import APIRouter, HTTPException
from pathlib import Path
from functools import lru_cache

import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf


router = APIRouter(
    prefix="/forecast",
    tags=["Forecast"]
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

FEATURE_DATASET = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "features.csv"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "models"
    / "best_lstm.keras"
)

FEATURE_SCALER_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "sequences"
    / "feature_scaler.pkl"
)

TARGET_SCALER_PATH = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "sequences"
    / "target_scaler.pkl"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "forecasts"
)

FORECAST_CSV = (
    OUTPUT_DIR
    / "final_24h_forecast.csv"
)

FORECAST_SUMMARY = (
    OUTPUT_DIR
    / "forecast_summary.txt"
)

FORECAST_METADATA = (
    OUTPUT_DIR
    / "forecast_metadata.json"
)


# ============================================================
# MODEL FEATURES
# ============================================================

METADATA_COLUMNS = [
    "DATETIME",
    "ZONEID",
    "SOURCE_TASK"
]


# ============================================================
# LOAD MODEL AND SCALERS ONCE
# ============================================================

@lru_cache(maxsize=1)
def load_forecasting_resources():

    print("\n" + "=" * 70)
    print("LOADING ELECTRICITY FORECASTING MODEL")
    print("=" * 70)

    print(f"[INFO] Model: {MODEL_PATH}")
    print(f"[INFO] Feature scaler: {FEATURE_SCALER_PATH}")
    print(f"[INFO] Target scaler: {TARGET_SCALER_PATH}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"LSTM model not found: {MODEL_PATH}"
        )

    if not FEATURE_SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Feature scaler not found: {FEATURE_SCALER_PATH}"
        )

    if not TARGET_SCALER_PATH.exists():
        raise FileNotFoundError(
            f"Target scaler not found: {TARGET_SCALER_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    feature_scaler = joblib.load(
        FEATURE_SCALER_PATH
    )

    target_scaler = joblib.load(
        TARGET_SCALER_PATH
    )

    print("[OK] LSTM model loaded")
    print(
        f"[INFO] Model input shape: "
        f"{model.input_shape}"
    )

    print(
        f"[INFO] Model output shape: "
        f"{model.output_shape}"
    )

    print("[OK] Feature scaler loaded")
    print("[OK] Target scaler loaded")

    return (
        model,
        feature_scaler,
        target_scaler
    )


# ============================================================
# GENERATE FRESH 24-HOUR FORECAST
# ============================================================

def generate_forecast():

    (
        model,
        feature_scaler,
        target_scaler
    ) = load_forecasting_resources()


    # --------------------------------------------------------
    # Load feature dataset
    # --------------------------------------------------------

    if not FEATURE_DATASET.exists():

        raise FileNotFoundError(
            f"Feature dataset not found: "
            f"{FEATURE_DATASET}"
        )

    df = pd.read_csv(
        FEATURE_DATASET
    )

    print(
        f"[INFO] Feature dataset rows: "
        f"{len(df):,}"
    )

    print(
        f"[INFO] Feature dataset columns: "
        f"{len(df.columns)}"
    )


    # --------------------------------------------------------
    # Validate metadata columns
    # --------------------------------------------------------

    for column in METADATA_COLUMNS:

        if column not in df.columns:

            raise ValueError(
                f"Required column missing: {column}"
            )


    # --------------------------------------------------------
    # Process datetime
    # --------------------------------------------------------

    df["DATETIME"] = pd.to_datetime(
        df["DATETIME"],
        errors="coerce"
    )

    if df["DATETIME"].isna().any():

        raise ValueError(
            "Invalid DATETIME values found."
        )


    df = df.sort_values(
        "DATETIME"
    ).reset_index(drop=True)


    # --------------------------------------------------------
    # Determine model features
    # --------------------------------------------------------

    feature_columns = [
        column
        for column in df.columns
        if column not in METADATA_COLUMNS
    ]


    if len(feature_columns) != 47:

        raise ValueError(
            f"Expected 47 model features, "
            f"found {len(feature_columns)}."
        )


    # --------------------------------------------------------
    # Check scaler compatibility
    # --------------------------------------------------------

    if feature_scaler.n_features_in_ != 47:

        raise ValueError(
            "Feature scaler expects "
            f"{feature_scaler.n_features_in_} features, "
            "but the model requires 47."
        )


    # --------------------------------------------------------
    # Select latest 168 hours
    # --------------------------------------------------------

    if len(df) < 168:

        raise ValueError(
            "Not enough historical rows "
            "for a 168-hour input sequence."
        )


    latest = df.tail(168).copy()


    # --------------------------------------------------------
    # Check hourly continuity
    # --------------------------------------------------------

    time_difference = (
        latest["DATETIME"]
        .diff()
        .dropna()
    )

    expected_interval = pd.Timedelta(
        hours=1
    )

    if not (
        time_difference == expected_interval
    ).all():

        raise ValueError(
            "The latest 168 rows are not "
            "hourly continuous."
        )


    # --------------------------------------------------------
    # Check missing values
    # --------------------------------------------------------

    if latest[feature_columns].isna().any().any():

        raise ValueError(
            "Missing values found in "
            "latest feature window."
        )


    # --------------------------------------------------------
    # Prepare input
    # --------------------------------------------------------

    X = latest[
        feature_columns
    ].values.astype(np.float32)


    # --------------------------------------------------------
    # Scale input
    # --------------------------------------------------------

    X_scaled = feature_scaler.transform(
        X
    ).astype(np.float32)


    # --------------------------------------------------------
    # Add batch dimension
    # --------------------------------------------------------

    X_input = np.expand_dims(
        X_scaled,
        axis=0
    )


    # --------------------------------------------------------
    # Generate prediction
    # --------------------------------------------------------

    prediction_scaled = model.predict(
        X_input,
        verbose=0
    )


    prediction_scaled = np.asarray(
        prediction_scaled
    )


    if prediction_scaled.shape != (1, 24):

        raise ValueError(
            "Unexpected model output shape: "
            f"{prediction_scaled.shape}"
        )


    # --------------------------------------------------------
    # Convert back to original LOAD scale
    # --------------------------------------------------------

    prediction = target_scaler.inverse_transform(
        prediction_scaled.reshape(-1, 1)
    ).flatten()


    # --------------------------------------------------------
    # Create future timestamps
    # --------------------------------------------------------

    last_timestamp = latest[
        "DATETIME"
    ].iloc[-1]


    future_timestamps = pd.date_range(
        start=last_timestamp
        + pd.Timedelta(hours=1),
        periods=24,
        freq="h"
    )


    # --------------------------------------------------------
    # Create forecast dataframe
    # --------------------------------------------------------

    forecast_df = pd.DataFrame({

        "HORIZON_HOUR": range(1, 25),

        "DATETIME": future_timestamps,

        "FORECAST_LOAD": prediction

    })


    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------

    peak_index = (
        forecast_df["FORECAST_LOAD"]
        .idxmax()
    )

    minimum_index = (
        forecast_df["FORECAST_LOAD"]
        .idxmin()
    )


    peak_row = forecast_df.loc[
        peak_index
    ]

    minimum_row = forecast_df.loc[
        minimum_index
    ]


    summary = {

        "forecast_hours": 24,

        "historical_start":
            str(
                latest["DATETIME"].iloc[0]
            ),

        "historical_end":
            str(
                latest["DATETIME"].iloc[-1]
            ),

        "forecast_start":
            str(
                future_timestamps[0]
            ),

        "forecast_end":
            str(
                future_timestamps[-1]
            ),

        "peak_demand":
            float(
                forecast_df[
                    "FORECAST_LOAD"
                ].max()
            ),

        "peak_time":
            str(
                peak_row["DATETIME"]
            ),

        "minimum_demand":
            float(
                forecast_df[
                    "FORECAST_LOAD"
                ].min()
            ),

        "minimum_time":
            str(
                minimum_row["DATETIME"]
            ),

        "mean_demand":
            float(
                forecast_df[
                    "FORECAST_LOAD"
                ].mean()
            ),

        "model":
            "LSTM",

        "input_hours":
            168,

        "output_hours":
            24,

        "feature_count":
            47
    }


    # --------------------------------------------------------
    # Save output
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )


    forecast_df.to_csv(
        FORECAST_CSV,
        index=False
    )


    # --------------------------------------------------------
    # Save metadata
    # --------------------------------------------------------

    metadata = {

        "model": "LSTM",

        "model_path":
            str(MODEL_PATH),

        "input_shape":
            [1, 168, 47],

        "output_shape":
            [1, 24],

        "feature_count":
            47,

        "historical_window":
            168,

        "forecast_horizon":
            24,

        "last_historical_timestamp":
            str(last_timestamp),

        "forecast_generated_at":
            str(pd.Timestamp.now()),

        "forecast_start":
            str(future_timestamps[0]),

        "forecast_end":
            str(future_timestamps[-1])

    }


    with open(
        FORECAST_METADATA,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )


    # --------------------------------------------------------
    # Save summary text
    # --------------------------------------------------------

    summary_text = f"""
ELECTRICITY DEMAND FORECAST
===========================

Model:
LSTM

Historical Window:
168 hours

Forecast Horizon:
24 hours

Historical Start:
{summary["historical_start"]}

Historical End:
{summary["historical_end"]}

Forecast Start:
{summary["forecast_start"]}

Forecast End:
{summary["forecast_end"]}

Peak Demand:
{summary["peak_demand"]:.4f}

Peak Time:
{summary["peak_time"]}

Minimum Demand:
{summary["minimum_demand"]:.4f}

Minimum Time:
{summary["minimum_time"]}

Mean Demand:
{summary["mean_demand"]:.4f}
"""


    with open(
        FORECAST_SUMMARY,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(
            summary_text.strip()
        )


    # --------------------------------------------------------
    # Convert to API response
    # --------------------------------------------------------

    forecast_data = []

    for _, row in forecast_df.iterrows():

        forecast_data.append({

            "horizon_hour":
                int(row["HORIZON_HOUR"]),

            "datetime":
                str(row["DATETIME"]),

            "forecast_load":
                float(row["FORECAST_LOAD"])

        })


    return {

        "status": "success",

        "message":
            "24-hour forecast generated successfully.",

        "model": "LSTM",

        "input_hours": 168,

        "forecast_hours": 24,

        "historical_end":
            str(last_timestamp),

        "forecast_start":
            str(future_timestamps[0]),

        "forecast_end":
            str(future_timestamps[-1]),

        "forecast":
            forecast_data,

        "summary": {

            "peak_demand":
                summary["peak_demand"],

            "peak_time":
                summary["peak_time"],

            "minimum_demand":
                summary["minimum_demand"],

            "minimum_time":
                summary["minimum_time"],

            "mean_demand":
                summary["mean_demand"]

        }

    }


# ============================================================
# GENERATE ENDPOINT
# ============================================================

@router.post("/generate")
def generate_new_forecast():

    try:

        print("\n" + "=" * 70)
        print("NEW FORECAST REQUEST")
        print("=" * 70)

        result = generate_forecast()

        print("[OK] Fresh 24-hour forecast generated.")

        return result

    except Exception as e:

        print(
            f"[ERROR] Forecast generation failed: {e}"
        )

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )


# ============================================================
# GET CURRENT SAVED FORECAST
# ============================================================

@router.get("")
def get_forecast():

    try:

        if not FORECAST_CSV.exists():

            raise HTTPException(
                status_code=404,
                detail=(
                    "Forecast CSV not found. "
                    "Generate a forecast first."
                )
            )


        df = pd.read_csv(
            FORECAST_CSV
        )


        forecast_data = []

        for _, row in df.iterrows():

            forecast_data.append({

                "horizon_hour":
                    int(row["HORIZON_HOUR"]),

                "datetime":
                    str(row["DATETIME"]),

                "forecast_load":
                    float(row["FORECAST_LOAD"])

            })


        peak_row = df.loc[
            df["FORECAST_LOAD"].idxmax()
        ]

        minimum_row = df.loc[
            df["FORECAST_LOAD"].idxmin()
        ]


        return {

            "status": "success",

            "forecast_hours":
                len(df),

            "forecast":
                forecast_data,

            "summary": {

                "peak_demand":
                    float(
                        df["FORECAST_LOAD"].max()
                    ),

                "peak_time":
                    str(
                        peak_row["DATETIME"]
                    ),

                "minimum_demand":
                    float(
                        df["FORECAST_LOAD"].min()
                    ),

                "minimum_time":
                    str(
                        minimum_row["DATETIME"]
                    ),

                "mean_demand":
                    float(
                        df["FORECAST_LOAD"].mean()
                    )

            }

        }


    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Failed to load forecast: {str(e)}"
        )


# ============================================================
# GET FORECAST SUMMARY
# ============================================================

@router.get("/summary")
def get_forecast_summary():

    try:

        if not FORECAST_SUMMARY.exists():

            raise HTTPException(
                status_code=404,
                detail="Forecast summary file not found."
            )


        with open(
            FORECAST_SUMMARY,
            "r",
            encoding="utf-8"
        ) as file:

            summary = file.read()


        return {

            "status": "success",

            "summary": summary

        }


    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=(
                f"Failed to load forecast summary: "
                f"{str(e)}"
            )
        )


# ============================================================
# GET FORECAST METADATA
# ============================================================

@router.get("/metadata")
def get_forecast_metadata():

    try:

        if not FORECAST_METADATA.exists():

            raise HTTPException(
                status_code=404,
                detail="Forecast metadata file not found."
            )


        with open(
            FORECAST_METADATA,
            "r",
            encoding="utf-8"
        ) as file:

            metadata = json.load(file)


        return {

            "status": "success",

            "metadata": metadata

        }


    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=(
                f"Failed to load forecast metadata: "
                f"{str(e)}"
            )
        )