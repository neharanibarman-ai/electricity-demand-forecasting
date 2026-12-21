import sys
from pathlib import Path

import pandas as pd


SRC_DIR = Path(__file__).resolve().parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from config import PROCESSED_FILE


def validate_processed_data():

    print("==========================================")
    print("PROCESSED DATA VALIDATION")
    print("==========================================")

    if not PROCESSED_FILE.exists():

        print(
            f"ERROR: Processed file not found:\n"
            f"{PROCESSED_FILE}"
        )

        print(
            "\nRun preprocessing.py first."
        )

        return

    df = pd.read_csv(
        PROCESSED_FILE,
        parse_dates=["DATETIME"]
    )

    print(
        f"\nRows: {len(df)}"
    )

    print(
        f"Columns: {len(df.columns)}"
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

    print("\nMissing values:")

    missing = df.isnull().sum()

    print(
        missing[missing > 0]
    )

    print("\nRows per task:")

    print(
        df.groupby("SOURCE_TASK")
        .size()
    )

    print("\nLoad statistics:")

    print(
        df["LOAD"].describe()
    )

    print("\nFirst 5 rows:")

    print(
        df.head().to_string()
    )

    print("\nLast 5 rows:")

    print(
        df.tail().to_string()
    )

    print("\n==========================================")
    print("VALIDATION COMPLETE")
    print("==========================================")


if __name__ == "__main__":
    validate_processed_data()