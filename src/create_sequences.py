import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib


# ============================================================
# Make src directory importable
# ============================================================

SRC_DIR = Path(__file__).resolve().parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from config import (
    PROCESSED_DIR,
    LOOKBACK_HOURS,
    FORECAST_HORIZON,
)


# ============================================================
# Configuration
# ============================================================

FEATURE_FILE = (
    PROCESSED_DIR / "features.csv"
)

SEQUENCE_DIR = (
    PROCESSED_DIR / "sequences"
)

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


# ============================================================
# Features used by the LSTM
# ============================================================

FEATURE_COLUMNS = [
    # Current load
    "LOAD",

    # Historical load
    "load_lag_1",
    "load_lag_24",
    "load_lag_48",
    "load_lag_168",

    # Rolling statistics
    "load_rolling_mean_24",
    "load_rolling_std_24",
    "load_rolling_mean_168",
    "load_rolling_std_168",

    # Calendar
    "hour",
    "day_of_week",
    "day_of_month",
    "day_of_year",
    "month",
    "week_of_year",
    "is_weekend",

    # Cyclic
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",

    # Weather
    "w1",
    "w2",
    "w3",
    "w4",
    "w5",
    "w6",
    "w7",
    "w8",
    "w9",
    "w10",
    "w11",
    "w12",
    "w13",
    "w14",
    "w15",
    "w16",
    "w17",
    "w18",
    "w19",
    "w20",
    "w21",
    "w22",
    "w23",
    "w24",
    "w25",
]


TARGET_COLUMN = "LOAD"


# ============================================================
# Create sequences
# ============================================================

def create_sequences(
    feature_array,
    target_array,
    lookback,
    horizon
):
    """
    Create sliding-window sequences.

    X:
        Previous `lookback` hours

    y:
        Next `horizon` hours
    """

    X = []
    y = []

    total_length = len(feature_array)

    max_start = (
        total_length
        - lookback
        - horizon
        + 1
    )

    for i in range(max_start):

        X.append(
            feature_array[
                i : i + lookback
            ]
        )

        y.append(
            target_array[
                i + lookback :
                i + lookback + horizon
            ]
        )

    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.float32)
    )


# ============================================================
# Main
# ============================================================

def prepare_sequences():

    print("==========================================")
    print("LSTM SEQUENCE PREPARATION")
    print("==========================================")

    # ========================================================
    # 1. Load feature dataset
    # ========================================================

    if not FEATURE_FILE.exists():

        raise FileNotFoundError(
            f"Feature dataset not found:\n"
            f"{FEATURE_FILE}\n\n"
            f"Run feature_engineering.py first."
        )

    print(
        f"\nLoading:\n{FEATURE_FILE}"
    )

    df = pd.read_csv(
        FEATURE_FILE,
        parse_dates=["DATETIME"]
    )

    df = df.sort_values(
        "DATETIME"
    ).reset_index(drop=True)

    print(
        f"Total rows: {len(df)}"
    )

    # ========================================================
    # 2. Validate features
    # ========================================================

    print("\nChecking feature columns...")

    missing_features = [
        column
        for column in FEATURE_COLUMNS
        if column not in df.columns
    ]

    if missing_features:

        raise ValueError(
            "Missing feature columns:\n"
            + "\n".join(missing_features)
        )

    print(
        f"Features available: "
        f"{len(FEATURE_COLUMNS)}"
    )

    # ========================================================
    # 3. Check missing values
    # ========================================================

    if (
        df[FEATURE_COLUMNS]
        .isnull()
        .any()
        .any()
    ):

        raise ValueError(
            "Missing values detected "
            "in feature dataset."
        )

    print(
        "Missing values: 0"
    )

    # ========================================================
    # 4. Chronological split
    # ========================================================

    total_rows = len(df)

    train_end = int(
        total_rows * TRAIN_RATIO
    )

    validation_end = int(
        total_rows
        * (TRAIN_RATIO + VALIDATION_RATIO)
    )

    train_df = df.iloc[
        :train_end
    ].copy()

    validation_df = df.iloc[
        train_end:validation_end
    ].copy()

    test_df = df.iloc[
        validation_end:
    ].copy()

    print("\n==========================================")
    print("CHRONOLOGICAL DATA SPLIT")
    print("==========================================")

    print(
        f"Training rows   : {len(train_df)}"
    )

    print(
        f"Validation rows : {len(validation_df)}"
    )

    print(
        f"Testing rows    : {len(test_df)}"
    )

    print("\nTraining period:")

    print(
        train_df["DATETIME"].min(),
        "→",
        train_df["DATETIME"].max()
    )

    print("\nValidation period:")

    print(
        validation_df["DATETIME"].min(),
        "→",
        validation_df["DATETIME"].max()
    )

    print("\nTesting period:")

    print(
        test_df["DATETIME"].min(),
        "→",
        test_df["DATETIME"].max()
    )

    # ========================================================
    # 5. Extract feature and target arrays
    # ========================================================

    X_train_raw = train_df[
        FEATURE_COLUMNS
    ].values

    X_validation_raw = validation_df[
        FEATURE_COLUMNS
    ].values

    X_test_raw = test_df[
        FEATURE_COLUMNS
    ].values

    y_train_raw = train_df[
        TARGET_COLUMN
    ].values.reshape(-1, 1)

    y_validation_raw = validation_df[
        TARGET_COLUMN
    ].values.reshape(-1, 1)

    y_test_raw = test_df[
        TARGET_COLUMN
    ].values.reshape(-1, 1)

    # ========================================================
    # 6. Scale features
    # ========================================================

    print("\n==========================================")
    print("FEATURE SCALING")
    print("==========================================")

    print(
        "Fitting feature scaler on TRAINING data only..."
    )

    feature_scaler = MinMaxScaler()

    X_train_scaled = (
        feature_scaler.fit_transform(
            X_train_raw
        )
    )

    X_validation_scaled = (
        feature_scaler.transform(
            X_validation_raw
        )
    )

    X_test_scaled = (
        feature_scaler.transform(
            X_test_raw
        )
    )

    # ========================================================
    # 7. Scale target
    # ========================================================

    print(
        "Fitting target scaler on TRAINING data only..."
    )

    target_scaler = MinMaxScaler()

    y_train_scaled = (
        target_scaler.fit_transform(
            y_train_raw
        )
    )

    y_validation_scaled = (
        target_scaler.transform(
            y_validation_raw
        )
    )

    y_test_scaled = (
        target_scaler.transform(
            y_test_raw
        )
    )

    # ========================================================
    # 8. Create sequences
    # ========================================================

    print("\n==========================================")
    print("CREATING LSTM SEQUENCES")
    print("==========================================")

    print(
        f"Lookback hours   : {LOOKBACK_HOURS}"
    )

    print(
        f"Forecast horizon : {FORECAST_HORIZON}"
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    X_train, y_train = create_sequences(
        X_train_scaled,
        y_train_scaled.flatten(),
        LOOKBACK_HOURS,
        FORECAST_HORIZON
    )

    # --------------------------------------------------------
    # Validation
    # --------------------------------------------------------

    X_validation, y_validation = create_sequences(
        X_validation_scaled,
        y_validation_scaled.flatten(),
        LOOKBACK_HOURS,
        FORECAST_HORIZON
    )

    # --------------------------------------------------------
    # Testing
    # --------------------------------------------------------

    X_test, y_test = create_sequences(
        X_test_scaled,
        y_test_scaled.flatten(),
        LOOKBACK_HOURS,
        FORECAST_HORIZON
    )

    # ========================================================
    # 9. Display shapes
    # ========================================================

    print("\n==========================================")
    print("SEQUENCE SHAPES")
    print("==========================================")

    print(
        f"X_train      : {X_train.shape}"
    )

    print(
        f"y_train      : {y_train.shape}"
    )

    print(
        f"X_validation : {X_validation.shape}"
    )

    print(
        f"y_validation : {y_validation.shape}"
    )

    print(
        f"X_test       : {X_test.shape}"
    )

    print(
        f"y_test       : {y_test.shape}"
    )

    # ========================================================
    # 10. Create output directory
    # ========================================================

    SEQUENCE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # ========================================================
    # 11. Save arrays
    # ========================================================

    print("\nSaving sequence datasets...")

    np.save(
        SEQUENCE_DIR / "X_train.npy",
        X_train
    )

    np.save(
        SEQUENCE_DIR / "y_train.npy",
        y_train
    )

    np.save(
        SEQUENCE_DIR / "X_validation.npy",
        X_validation
    )

    np.save(
        SEQUENCE_DIR / "y_validation.npy",
        y_validation
    )

    np.save(
        SEQUENCE_DIR / "X_test.npy",
        X_test
    )

    np.save(
        SEQUENCE_DIR / "y_test.npy",
        y_test
    )

    # ========================================================
    # 12. Save scalers
    # ========================================================

    joblib.dump(
        feature_scaler,
        SEQUENCE_DIR / "feature_scaler.pkl"
    )

    joblib.dump(
        target_scaler,
        SEQUENCE_DIR / "target_scaler.pkl"
    )

    # ========================================================
    # 13. Save feature names
    # ========================================================

    with open(
        SEQUENCE_DIR / "feature_names.txt",
        "w",
        encoding="utf-8"
    ) as file:

        for feature in FEATURE_COLUMNS:
            file.write(
                feature + "\n"
            )

    # ========================================================
    # 14. Final validation
    # ========================================================

    print("\n==========================================")
    print("SEQUENCE PREPARATION COMPLETE")
    print("==========================================")

    print(
        f"Output directory:\n{SEQUENCE_DIR}"
    )

    print("\nSaved files:")

    print("X_train.npy")
    print("y_train.npy")
    print("X_validation.npy")
    print("y_validation.npy")
    print("X_test.npy")
    print("y_test.npy")
    print("feature_scaler.pkl")
    print("target_scaler.pkl")
    print("feature_names.txt")

    print("\nExpected LSTM input shape:")

    print(
        f"(samples, {LOOKBACK_HOURS}, "
        f"{len(FEATURE_COLUMNS)})"
    )

    print("\nExpected target shape:")

    print(
        f"(samples, {FORECAST_HORIZON})"
    )


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    prepare_sequences()