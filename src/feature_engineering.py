import sys
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# Make src directory importable
# ============================================================

SRC_DIR = Path(__file__).resolve().parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from config import (
    PROCESSED_FILE,
    PROCESSED_DIR,
)


# ============================================================
# Feature Engineering
# ============================================================

def create_features():

    print("==========================================")
    print("ELECTRICITY DEMAND FEATURE ENGINEERING")
    print("==========================================")

    # --------------------------------------------------------
    # Load cleaned dataset
    # --------------------------------------------------------

    if not PROCESSED_FILE.exists():

        raise FileNotFoundError(
            f"Processed dataset not found:\n"
            f"{PROCESSED_FILE}\n\n"
            f"Run preprocessing.py first."
        )

    print(
        f"\nLoading:\n{PROCESSED_FILE}"
    )

    df = pd.read_csv(
        PROCESSED_FILE,
        parse_dates=["DATETIME"]
    )

    print(
        f"Loaded rows: {len(df)}"
    )

    # --------------------------------------------------------
    # Sort chronologically
    # --------------------------------------------------------

    df = df.sort_values(
        "DATETIME"
    ).reset_index(drop=True)

    # ========================================================
    # 1. CALENDAR FEATURES
    # ========================================================

    print("\nCreating calendar features...")

    df["hour"] = df["DATETIME"].dt.hour

    df["day_of_week"] = (
        df["DATETIME"].dt.dayofweek
    )

    df["day_of_month"] = (
        df["DATETIME"].dt.day
    )

    df["day_of_year"] = (
        df["DATETIME"].dt.dayofyear
    )

    df["month"] = (
        df["DATETIME"].dt.month
    )

    df["week_of_year"] = (
        df["DATETIME"].dt.isocalendar().week.astype(int)
    )

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    # ========================================================
    # 2. CYCLIC FEATURES
    # ========================================================

    print("Creating cyclic time features...")

    # --------------------------------------------------------
    # Hour
    # --------------------------------------------------------

    df["hour_sin"] = np.sin(
        2 * np.pi * df["hour"] / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * df["hour"] / 24
    )

    # --------------------------------------------------------
    # Day of week
    # --------------------------------------------------------

    df["dow_sin"] = np.sin(
        2 * np.pi * df["day_of_week"] / 7
    )

    df["dow_cos"] = np.cos(
        2 * np.pi * df["day_of_week"] / 7
    )

    # --------------------------------------------------------
    # Month
    # --------------------------------------------------------

    df["month_sin"] = np.sin(
        2 * np.pi * (df["month"] - 1) / 12
    )

    df["month_cos"] = np.cos(
        2 * np.pi * (df["month"] - 1) / 12
    )

    # ========================================================
    # 3. HISTORICAL LOAD FEATURES
    # ========================================================

    print("Creating load lag features...")

    # Previous hour
    df["load_lag_1"] = (
        df["LOAD"].shift(1)
    )

    # Same hour previous day
    df["load_lag_24"] = (
        df["LOAD"].shift(24)
    )

    # Same hour two days ago
    df["load_lag_48"] = (
        df["LOAD"].shift(48)
    )

    # Same hour previous week
    df["load_lag_168"] = (
        df["LOAD"].shift(168)
    )

    # ========================================================
    # 4. ROLLING LOAD FEATURES
    # ========================================================

    print("Creating rolling load statistics...")

    # Previous 24-hour average
    df["load_rolling_mean_24"] = (
        df["LOAD"]
        .shift(1)
        .rolling(window=24)
        .mean()
    )

    # Previous 24-hour standard deviation
    df["load_rolling_std_24"] = (
        df["LOAD"]
        .shift(1)
        .rolling(window=24)
        .std()
    )

    # Previous 168-hour average
    df["load_rolling_mean_168"] = (
        df["LOAD"]
        .shift(1)
        .rolling(window=168)
        .mean()
    )

    # Previous 168-hour standard deviation
    df["load_rolling_std_168"] = (
        df["LOAD"]
        .shift(1)
        .rolling(window=168)
        .std()
    )

    # ========================================================
    # 5. WEATHER FEATURES
    # ========================================================

    print("Keeping weather features: w1 ... w25")

    weather_columns = [
        column
        for column in df.columns
        if column.startswith("w")
        and column[1:].isdigit()
    ]

    print(
        f"Weather features found: "
        f"{len(weather_columns)}"
    )

    # ========================================================
    # 6. REMOVE INITIAL ROWS
    # ========================================================

    print(
        "\nRemoving rows created by lag/rolling features..."
    )

    before = len(df)

    df = df.dropna(
        subset=[
            "load_lag_1",
            "load_lag_24",
            "load_lag_48",
            "load_lag_168",
            "load_rolling_mean_24",
            "load_rolling_std_24",
            "load_rolling_mean_168",
            "load_rolling_std_168",
        ]
    ).copy()

    removed = before - len(df)

    print(
        f"Rows removed: {removed}"
    )

    # ========================================================
    # 7. FINAL FEATURE LIST
    # ========================================================

    feature_columns = [

        # Historical load
        "LOAD",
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
        *weather_columns,
    ]

    # --------------------------------------------------------
    # Metadata columns
    # --------------------------------------------------------

    metadata_columns = [
        "DATETIME",
        "ZONEID",
        "SOURCE_TASK",
    ]

    final_columns = (
        metadata_columns
        + feature_columns
    )

    df = df[final_columns]

    # ========================================================
    # 8. VALIDATION
    # ========================================================

    print("\n==========================================")
    print("FEATURE DATASET VALIDATION")
    print("==========================================")

    print(
        f"Rows: {len(df)}"
    )

    print(
        f"Columns: {len(df.columns)}"
    )

    print(
        "\nDate range:"
    )

    print(
        "Start:",
        df["DATETIME"].min()
    )

    print(
        "End:",
        df["DATETIME"].max()
    )

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    missing = df.isnull().sum()

    missing = missing[
        missing > 0
    ]

    print("\nMissing values:")

    if len(missing) == 0:

        print("No missing values.")

    else:

        print(missing)

    # --------------------------------------------------------
    # Duplicate timestamps
    # --------------------------------------------------------

    duplicate_count = (
        df["DATETIME"]
        .duplicated()
        .sum()
    )

    print(
        f"\nDuplicate timestamps: "
        f"{duplicate_count}"
    )

    # ========================================================
    # 9. SAVE
    # ========================================================

    output_file = (
        PROCESSED_DIR / "features.csv"
    )

    df.to_csv(
        output_file,
        index=False
    )

    print("\n==========================================")
    print("FEATURE ENGINEERING COMPLETE")
    print("==========================================")

    print(
        f"Saved to:\n{output_file}"
    )

    print(
        f"\nFinal rows: {len(df)}"
    )

    print(
        f"Final columns: {len(df.columns)}"
    )

    print("\nFeature columns:")

    for i, column in enumerate(
        feature_columns,
        start=1
    ):
        print(
            f"{i:02d}. {column}"
        )


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    create_features()