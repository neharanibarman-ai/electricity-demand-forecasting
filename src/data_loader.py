from pathlib import Path

import pandas as pd

from config import (
    RAW_LOAD_DIR,
    TASKS,
    TARGET_COLUMN,
    EXPECTED_COLUMNS,
)


def load_task(task_number):
    """
    Load a single GEFCom2014 training file.
    """

    task_dir = RAW_LOAD_DIR / f"Task {task_number}"

    train_file = task_dir / f"L{task_number}-train.csv"

    if not train_file.exists():
        raise FileNotFoundError(
            f"Training file not found: {train_file}"
        )

    print(f"Loading Task {task_number}: {train_file}")

    df = pd.read_csv(train_file)

    return df


def validate_columns(df, task_number):
    """
    Check that the expected columns exist.
    """

    missing_columns = [
        column
        for column in EXPECTED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Task {task_number} is missing columns: "
            f"{missing_columns}"
        )


def clean_task(df, task_number):
    """
    Basic cleaning for one task.
    """

    validate_columns(df, task_number)

    # Keep only the expected columns.
    df = df[EXPECTED_COLUMNS].copy()

    # Remove completely empty rows.
    df = df.dropna(how="all")

    # Convert LOAD to numeric.
    df[TARGET_COLUMN] = pd.to_numeric(
        df[TARGET_COLUMN],
        errors="coerce"
    )

    # Convert weather variables to numeric.
    for column in EXPECTED_COLUMNS[3:]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Remove rows where LOAD is missing.
    # These rows cannot be used for supervised forecasting.
    before = len(df)

    df = df.dropna(
        subset=[TARGET_COLUMN]
    ).copy()

    removed = before - len(df)

    print(
        f"Task {task_number}: "
        f"removed {removed} rows with missing LOAD"
    )

    df["SOURCE_TASK"] = task_number

    return df


def load_all_tasks():
    """
    Load and clean Tasks 1–15.
    """

    all_data = []

    for task_number in TASKS:

        df = load_task(task_number)

        df = clean_task(
            df,
            task_number
        )

        all_data.append(df)

        print(
            f"Task {task_number}: "
            f"{len(df)} usable rows"
        )

    combined = pd.concat(
        all_data,
        ignore_index=True
    )

    return combined


if __name__ == "__main__":

    df = load_all_tasks()

    print("\n================================")
    print("COMBINED DATASET")
    print("================================")

    print(
        f"Rows: {len(df)}"
    )

    print(
        f"Columns: {len(df.columns)}"
    )

    print("\nRows per task:")

    print(
        df.groupby("SOURCE_TASK")
        .size()
    )