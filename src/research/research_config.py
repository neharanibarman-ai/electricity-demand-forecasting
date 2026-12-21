"""
Synthetic future-weather uncertainty levels.

These represent base Gaussian error standard-deviation scales in °C:
    U0:   0.0°C
    U0.5: 0.5°C
    U1:   1.0°C
    U2:   2.0°C
    U3:   3.0°C
                                                                   
The generated errors are:
    - converted to Fahrenheit differences before being added to
      the dataset's Fahrenheit weather values
    - temporally correlated
    - horizon dependent
    - reproducible

Gaussian errors are unbounded; these levels are not maximum error limits.
"""

from pathlib import Path


# =====================================================================
# PROJECT PATHS
# =====================================================================

CURRENT_FILE = Path(__file__).resolve()

RESEARCH_DIR = CURRENT_FILE.parent

SRC_DIR = RESEARCH_DIR.parent

PROJECT_ROOT = SRC_DIR.parent


# =====================================================================
# DATASET
# =====================================================================

FEATURE_FILE = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "features.csv"
)


# =====================================================================
# RESEARCH OUTPUT
# =====================================================================

RESEARCH_OUTPUT_DIR = (
    PROJECT_ROOT
    / "dataset"
    / "processed"
    / "research_corrected"
)


# Backward-compatible name
RESEARCH_DIR = RESEARCH_OUTPUT_DIR


# =====================================================================
# FORECAST CONFIGURATION
# =====================================================================

LOOKBACK = 168          # Previous 7 days
HORIZON = 24            # Next 24 hours


# =====================================================================
# CHRONOLOGICAL SPLIT
# =====================================================================

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


# =====================================================================
# TARGET
# =====================================================================

TARGET = "LOAD"


# =====================================================================
# WEATHER FEATURES
# =====================================================================

WEATHER_COLUMNS = [
    f"w{i}"
    for i in range(1, 26)
]


# =====================================================================
# TEMPORAL FEATURES
# =====================================================================

TEMPORAL_COLUMNS = [
    "hour",
    "day_of_week",
    "day_of_month",
    "day_of_year",
    "month",
    "week_of_year",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
]


# =====================================================================
# HISTORICAL LOAD FEATURES
# =====================================================================

HISTORICAL_LOAD_COLUMNS = [
    "LOAD",
    "load_lag_1",
    "load_lag_24",
    "load_lag_48",
    "load_lag_168",
    "load_rolling_mean_24",
    "load_rolling_std_24",
    "load_rolling_mean_168",
    "load_rolling_std_168",
]


# =====================================================================
# WEATHER UNCERTAINTY
# =====================================================================

"""
Synthetic future-weather uncertainty levels.

These represent temperature forecast error magnitudes in °C.

U0:
    Perfect weather information.

U0.5:
    Approximately ±0.5°C uncertainty.

U1:
    Approximately ±1.0°C uncertainty.

U2:
    Approximately ±2.0°C uncertainty.

U3:
    Approximately ±3.0°C uncertainty.

The uncertainty generator additionally makes the error:
    - horizon dependent
    - temporally correlated
    - reproducible
"""

UNCERTAINTY_LEVELS = [
    0.0,
    0.5,
    1.0,
    2.0,
    3.0,
]


# =====================================================================
# REPRODUCIBILITY
# =====================================================================

SEED = 42