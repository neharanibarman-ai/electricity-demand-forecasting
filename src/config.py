from pathlib import Path


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_LOAD_DIR = PROJECT_ROOT / "dataset" / "raw" / "Load"
PROCESSED_DIR = PROJECT_ROOT / "dataset" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


# ============================================================
# DATASET SETTINGS
# ============================================================

TASKS = list(range(1, 16))

ZONE_ID = 1

TARGET_COLUMN = "LOAD"

WEATHER_COLUMNS = [
    f"w{i}" for i in range(1, 26)
]

EXPECTED_COLUMNS = [
    "ZONEID",
    "TIMESTAMP",
    TARGET_COLUMN,
    *WEATHER_COLUMNS
]


# ============================================================
# FORECASTING SETTINGS
# ============================================================

# Number of historical hours used as model input
LOOKBACK_HOURS = 168

# Number of hours to forecast
FORECAST_HORIZON = 24


# ============================================================
# PROCESSING SETTINGS
# ============================================================

PROCESSED_FILE = PROCESSED_DIR / "load_clean.csv"

VALIDATION_REPORT = OUTPUT_DIR / "data_validation_report.txt"