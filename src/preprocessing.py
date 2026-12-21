import sys
from pathlib import Path

import pandas as pd


# ============================================================
# Make src directory importable
# ============================================================

SRC_DIR = Path(__file__).resolve().parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from config import (
    PROCESSED_DIR,
    OUTPUT_DIR,
    TASKS,
    TARGET_COLUMN,
    WEATHER_COLUMNS,
    PROCESSED_FILE,
)

from data_loader import load_task
from timestamp_parser import parse_timestamps


# ============================================================
# Expected month for Tasks 2-15
# ============================================================

TASK_MONTH = {
    2: 10,
    3: 11,
    4: 12,
    5: 1,
    6: 2,
    7: 3,
    8: 4,
    9: 5,
    10: 6,
    11: 7,
    12: 8,
    13: 9,
    14: 10,
    15: 11,
}


# ============================================================
# Task 1 timestamp reconstruction
# ============================================================

def generate_task1_timestamps(number_of_rows):
    """
    Task 1 contains a continuous hourly sequence.

    The raw Task 1 file contains exactly 85,440 hourly rows:

        2001-01-01 01:00
                  ...
        2010-10-01 00:00

    The timestamp strings in Task 1 are ambiguous because
    the compact MDDYYYY representation does not preserve
    leading zeros.

    Therefore, reconstruct the timestamps from row order.
    """

    expected_rows = 85440

    if number_of_rows != expected_rows:
        raise ValueError(
            f"Unexpected Task 1 row count: "
            f"{number_of_rows}. "
            f"Expected {expected_rows}."
        )

    start = pd.Timestamp("2001-01-01 01:00:00")

    return pd.date_range(
        start=start,
        periods=number_of_rows,
        freq="h"
    )


# ============================================================
# Process one task
# ============================================================

def process_task(task_number):

    print(f"\nProcessing Task {task_number}...")

    df = load_task(task_number)

    print(f"Original rows: {len(df)}")

    # --------------------------------------------------------
    # Convert LOAD to numeric
    # --------------------------------------------------------

    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="coerce"
    )

    # --------------------------------------------------------
    # Convert weather columns to numeric
    # --------------------------------------------------------

    for column in WEATHER_COLUMNS:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # --------------------------------------------------------
    # Task 1
    # --------------------------------------------------------

    if task_number == 1:

        # ----------------------------------------------------
        # Generate exact chronological timestamps
        # ----------------------------------------------------

        df["DATETIME"] = generate_task1_timestamps(
            len(df)
        )

        timestamp_invalid = df["DATETIME"].isna().sum()

        print(
            f"Task 1: invalid timestamps = "
            f"{timestamp_invalid}"
        )

        # ----------------------------------------------------
        # Remove rows without LOAD
        # ----------------------------------------------------

        before_rows = len(df)

        df = df.dropna(
            subset=[TARGET_COLUMN]
        ).copy()

        removed_rows = before_rows - len(df)

        print(
            f"Task 1: removed "
            f"{removed_rows} rows with missing LOAD"
        )

        print(
            f"Task 1: "
            f"{df['DATETIME'].min()} → "
            f"{df['DATETIME'].max()}"
        )

    # --------------------------------------------------------
    # Tasks 2-15
    # --------------------------------------------------------

    else:

        # ----------------------------------------------------
        # Remove missing LOAD
        # ----------------------------------------------------

        before_rows = len(df)

        df = df.dropna(
            subset=[TARGET_COLUMN]
        ).copy()

        removed_rows = before_rows - len(df)

        print(
            f"Task {task_number}: "
            f"removed {removed_rows} rows "
            f"with missing LOAD"
        )

        # ----------------------------------------------------
        # Parse timestamp
        # ----------------------------------------------------

        expected_month = TASK_MONTH[task_number]

        df["DATETIME"] = parse_timestamps(
            df["TIMESTAMP"],
            expected_month=expected_month
        )

        invalid_count = df["DATETIME"].isna().sum()

        print(
            f"Task {task_number}: "
            f"invalid timestamps = "
            f"{invalid_count}"
        )

        if invalid_count > 0:

            print(
                f"WARNING: Task {task_number} "
                f"still contains invalid timestamps."
            )

        # ----------------------------------------------------
        # Remove invalid timestamps
        # ----------------------------------------------------

        df = df.dropna(
            subset=["DATETIME"]
        ).copy()

        # ----------------------------------------------------
        # Show date range
        # ----------------------------------------------------

        if len(df) > 0:

            print(
                f"Task {task_number}: "
                f"{df['DATETIME'].min()} → "
                f"{df['DATETIME'].max()}"
            )

    # --------------------------------------------------------
    # Add task identifier
    # --------------------------------------------------------

    df["SOURCE_TASK"] = task_number

    return df


# ============================================================
# Main preprocessing
# ============================================================

def preprocess():

    print("==========================================")
    print("ELECTRICITY DEMAND DATA PREPROCESSING")
    print("==========================================")

    all_data = []

    # --------------------------------------------------------
    # Process all tasks
    # --------------------------------------------------------

    for task_number in TASKS:

        task_df = process_task(
            task_number
        )

        all_data.append(task_df)

    # --------------------------------------------------------
    # Combine
    # --------------------------------------------------------

    df = pd.concat(
        all_data,
        ignore_index=True
    )

    print("\n==========================================")
    print("COMBINED DATA")
    print("==========================================")

    print(
        f"Rows before sorting: {len(df)}"
    )

    # --------------------------------------------------------
    # Sort chronologically
    # --------------------------------------------------------

    df = df.sort_values(
        "DATETIME"
    ).reset_index(drop=True)

    # --------------------------------------------------------
    # Duplicate timestamp check
    # --------------------------------------------------------

    duplicate_timestamps = (
        df["DATETIME"]
        .duplicated()
        .sum()
    )

    print(
        f"Duplicate timestamps: "
        f"{duplicate_timestamps}"
    )

    # --------------------------------------------------------
    # Check continuity
    # --------------------------------------------------------

    print("\nChecking hourly continuity...")

    time_difference = (
        df["DATETIME"]
        .diff()
        .dropna()
    )

    # Only consider positive differences here.
    # A zero/negative difference means duplicate or
    # non-increasing timestamp.

    duplicate_or_non_increasing = (
        time_difference <= pd.Timedelta(0)
    ).sum()

    gaps = time_difference[
        time_difference > pd.Timedelta(hours=1)
    ]

    print(
        f"Time gaps > 1 hour: "
        f"{len(gaps)}"
    )

    print(
        f"Duplicate/non-increasing timestamps: "
        f"{duplicate_or_non_increasing}"
    )

    if len(gaps) > 0:

        print("\nFirst detected gaps:")

        print(
            gaps.head(20)
        )

    # --------------------------------------------------------
    # Remove duplicates
    # --------------------------------------------------------

    if duplicate_timestamps > 0:

        print(
            "\nWARNING: duplicate timestamps detected."
        )

        df = df.drop_duplicates(
            subset=["DATETIME"],
            keep="first"
        ).reset_index(drop=True)

    # --------------------------------------------------------
    # Final column order
    # --------------------------------------------------------

    columns = [
        "ZONEID",
        "DATETIME",
        "TIMESTAMP",
        TARGET_COLUMN,
        *WEATHER_COLUMNS,
        "SOURCE_TASK",
    ]

    df = df[columns]

    # --------------------------------------------------------
    # Create directories
    # --------------------------------------------------------

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # Save
    # --------------------------------------------------------

    df.to_csv(
        PROCESSED_FILE,
        index=False
    )

    # --------------------------------------------------------
    # Final statistics
    # --------------------------------------------------------

    print("\n==========================================")
    print("PROCESSING COMPLETE")
    print("==========================================")

    print(
        f"Saved to:\n{PROCESSED_FILE}"
    )

    print(
        f"\nFinal rows: {len(df)}"
    )

    print(
        f"Final columns: {len(df.columns)}"
    )

    print("\nDate range:")

    print(
        "Start:",
        df["DATETIME"].min()
    )

    print(
        "End:",
        df["DATETIME"].max()
    )

    print("\nRows per task:")

    print(
        df.groupby("SOURCE_TASK").size()
    )

    print("\nMissing values:")

    missing = df.isnull().sum()

    missing = missing[
        missing > 0
    ]

    if len(missing) == 0:

        print("No missing values.")

    else:

        print(missing)


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    preprocess()