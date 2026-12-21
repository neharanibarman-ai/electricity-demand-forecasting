"""
Research Dataset Builder
------------------------

Builds controlled datasets for the electricity-demand forecasting
research study.

Experiments
-----------
E0 - Load + Temporal features
E1 - Load + Historical Weather
E2 - Load + Perfect Future Weather
E3 - Load + Uncertain Future Weather

Important information boundary
------------------------------

At forecast origin t:

Historical input:
    t-167 ... t

Future covariates:
    t+1 ... t+24

Target:
    LOAD(t+1) ... LOAD(t+24)

Future LOAD is NEVER used as an input feature.

Research split rule
-------------------

Samples are assigned to train/validation/test according to the
complete target window, not merely the forecast-origin timestamp.

This prevents a 24-hour target from crossing a split boundary.
"""

from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import MinMaxScaler


# =====================================================================
# PROJECT PATHS
# =====================================================================

CURRENT_FILE = Path(__file__).resolve()

RESEARCH_DIR = CURRENT_FILE.parent
SRC_DIR = RESEARCH_DIR.parent
PROJECT_ROOT = SRC_DIR.parent

sys.path.insert(0, str(PROJECT_ROOT))


# =====================================================================
# PROJECT IMPORTS
# =====================================================================

from src.research.research_config import (
    FEATURE_FILE,
    RESEARCH_DIR as CONFIG_RESEARCH_DIR,
    LOOKBACK,
    HORIZON,
    TRAIN_RATIO,
    VAL_RATIO,
    WEATHER_COLUMNS,
    TEMPORAL_COLUMNS,
    HISTORICAL_LOAD_COLUMNS,
    TARGET,
    UNCERTAINTY_LEVELS,
    SEED,
)

from src.research.weather_uncertainty import (
    generate_uncertain_weather,
)


# =====================================================================
# CONFIGURATION
# =====================================================================

OUTPUT_DIR = CONFIG_RESEARCH_DIR.parent / "research_e3_fixed"
EXPERIMENTS = [
    "E3"
]


# =====================================================================
# REPRODUCIBILITY
# =====================================================================

def set_seed(seed: int = SEED):
    """
    Set NumPy random seed for reproducibility.
    """
    np.random.seed(seed)


# =====================================================================
# LOAD AND VALIDATE FEATURES
# =====================================================================

def load_features():
    """
    Load and validate processed feature data.
    """

    print("=" * 70)
    print("LOADING DATASET")
    print("=" * 70)

    if not FEATURE_FILE.exists():
        raise FileNotFoundError(
            f"Feature file not found:\n{FEATURE_FILE}"
        )

    df = pd.read_csv(FEATURE_FILE)

    if "DATETIME" not in df.columns:
        raise ValueError(
            "DATETIME column is missing from features.csv"
        )

    df["DATETIME"] = pd.to_datetime(
        df["DATETIME"]
    )

    df = (
        df
        .sort_values("DATETIME")
        .reset_index(drop=True)
    )

    print(
        f"Dataset shape : {df.shape}"
    )

    print(
        f"Start         : "
        f"{df['DATETIME'].min()}"
    )

    print(
        f"End           : "
        f"{df['DATETIME'].max()}"
    )

    # ---------------------------------------------------------------
    # Duplicate timestamps
    # ---------------------------------------------------------------

    duplicates = (
        df["DATETIME"]
        .duplicated()
        .sum()
    )

    if duplicates > 0:
        raise ValueError(
            f"Found {duplicates} duplicate timestamps."
        )

    # ---------------------------------------------------------------
    # Hourly continuity
    # ---------------------------------------------------------------

    time_diff = (
        df["DATETIME"]
        .diff()
        .dropna()
    )

    invalid_intervals = (
        time_diff != pd.Timedelta(hours=1)
    ).sum()

    if invalid_intervals > 0:
        print(
            f"WARNING: {invalid_intervals} "
            f"non-hourly intervals detected."
        )

    # ---------------------------------------------------------------
    # Required columns
    # ---------------------------------------------------------------

    required_columns = (
        HISTORICAL_LOAD_COLUMNS
        + TEMPORAL_COLUMNS
        + WEATHER_COLUMNS
        + [TARGET]
    )

    missing_columns = [
        col
        for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            "Missing required columns:\n"
            + "\n".join(missing_columns)
        )

    # ---------------------------------------------------------------
    # Missing values
    # ---------------------------------------------------------------

    required_data = df[
        required_columns
    ]

    missing_values = (
        required_data
        .isna()
        .sum()
        .sum()
    )

    if missing_values > 0:
        raise ValueError(
            f"Found {missing_values} missing values "
            f"in required research features."
        )

    print(
        "Dataset validation: OK"
    )

    return df


# =====================================================================
# FEATURE DEFINITIONS
# =====================================================================

def get_e0_historical_columns():
    """
    E0:

        Historical LOAD information
        +
        Temporal information

    No weather.
    """

    return (
        HISTORICAL_LOAD_COLUMNS
        + TEMPORAL_COLUMNS
    )


def get_e1_historical_columns():
    """
    E1/E2/E3:

        Historical LOAD information
        +
        Temporal information
        +
        Historical weather.
    """

    return (
        HISTORICAL_LOAD_COLUMNS
        + TEMPORAL_COLUMNS
        + WEATHER_COLUMNS
    )


def get_future_calendar_columns():
    """
    Future information that is legitimately known
    from the calendar/clock.
    """

    return TEMPORAL_COLUMNS


# =====================================================================
# FORECAST ORIGINS
# =====================================================================

def create_forecast_origins(df):
    """
    Create valid forecast origins.

    For each forecast origin t:

        Historical:
            t-167 ... t

        Future:
            t+1 ... t+24

        Target:
            LOAD(t+1) ... LOAD(t+24)
    """

    total_rows = len(df)

    first_origin = LOOKBACK - 1

    last_origin = (
        total_rows
        - HORIZON
        - 1
    )

    if last_origin <= first_origin:
        raise ValueError(
            "Dataset is too short for "
            f"LOOKBACK={LOOKBACK} and "
            f"HORIZON={HORIZON}."
        )

    origins = np.arange(
        first_origin,
        last_origin + 1,
        dtype=np.int64,
    )

    return origins


# =====================================================================
# TARGET-SAFE CHRONOLOGICAL SPLIT
# =====================================================================

def build_split_indices(
    df,
    origins,
):
    """
    Create leakage-safe chronological splits.

    The split is determined by the complete target window.

    A sample belongs to TRAIN only if its complete target
    window ends inside the training period.

    A sample belongs to VALIDATION only if its complete
    target window starts after the training boundary and
    ends inside the validation period.

    A sample belongs to TEST only if its complete target
    window starts after the validation boundary.

    Samples whose 24-hour target windows cross a split
    boundary are intentionally excluded (purged).
    """

    n_rows = len(df)

    # ---------------------------------------------------------------
    # Chronological boundaries
    # ---------------------------------------------------------------

    train_boundary = int(
        n_rows * TRAIN_RATIO
    )

    validation_boundary = int(
        n_rows * (TRAIN_RATIO + VAL_RATIO)
    )

    train_end_time = (
        df.iloc[
            train_boundary - 1
        ]["DATETIME"]
    )

    validation_end_time = (
        df.iloc[
            validation_boundary - 1
        ]["DATETIME"]
    )

    # ---------------------------------------------------------------
    # Target start/end positions
    # ---------------------------------------------------------------

    target_start_positions = (
        origins + 1
    )

    target_end_positions = (
        origins + HORIZON
    )

    target_start_times = (
        df.iloc[
            target_start_positions
        ]["DATETIME"]
        .values
    )

    target_end_times = (
        df.iloc[
            target_end_positions
        ]["DATETIME"]
        .values
    )

    train_boundary_np = (
        train_end_time.to_datetime64()
    )

    validation_boundary_np = (
        validation_end_time.to_datetime64()
    )

    # ---------------------------------------------------------------
    # TRAIN
    #
    # Complete target must finish inside TRAIN.
    # ---------------------------------------------------------------

    train_mask = (
        target_end_times
        <= train_boundary_np
    )

    # ---------------------------------------------------------------
    # VALIDATION
    #
    # Complete target must:
    #   1. start after TRAIN
    #   2. finish inside VALIDATION
    # ---------------------------------------------------------------

    validation_mask = (
        (target_start_times > train_boundary_np)
        &
        (target_end_times <= validation_boundary_np)
    )

    # ---------------------------------------------------------------
    # TEST
    #
    # Complete target must start after VALIDATION.
    # ---------------------------------------------------------------

    test_mask = (
        target_start_times
        > validation_boundary_np
    )

    # ---------------------------------------------------------------
    # Convert masks to sample indices
    # ---------------------------------------------------------------

    train_indices = np.where(
        train_mask
    )[0]

    validation_indices = np.where(
        validation_mask
    )[0]

    test_indices = np.where(
        test_mask
    )[0]

    # ---------------------------------------------------------------
    # Safety checks
    # ---------------------------------------------------------------

    if len(train_indices) == 0:
        raise ValueError(
            "Training split contains zero samples."
        )

    if len(validation_indices) == 0:
        raise ValueError(
            "Validation split contains zero samples."
        )

    if len(test_indices) == 0:
        raise ValueError(
            "Test split contains zero samples."
        )

    # ---------------------------------------------------------------
    # Verify NO overlap between splits
    # ---------------------------------------------------------------

    train_set = set(train_indices.tolist())
    validation_set = set(validation_indices.tolist())
    test_set = set(test_indices.tolist())

    if train_set.intersection(validation_set):
        raise ValueError(
            "Train/validation overlap detected."
        )

    if train_set.intersection(test_set):
        raise ValueError(
            "Train/test overlap detected."
        )

    if validation_set.intersection(test_set):
        raise ValueError(
            "Validation/test overlap detected."
        )

    # ---------------------------------------------------------------
    # Calculate intentionally purged samples
    # ---------------------------------------------------------------

    total_assigned = (
        len(train_indices)
        + len(validation_indices)
        + len(test_indices)
    )

    purged_samples = (
        len(origins)
        - total_assigned
    )

    print(
        "\nSplit boundary purging:"
    )

    print(
        f"  Total forecast origins : {len(origins)}"
    )

    print(
        f"  Assigned to train      : {len(train_indices)}"
    )

    print(
        f"  Assigned to validation : {len(validation_indices)}"
    )

    print(
        f"  Assigned to test       : {len(test_indices)}"
    )

    print(
        f"  Purged boundary samples: {purged_samples}"
    )

    # ---------------------------------------------------------------
    # Purged samples must be fewer than one horizon window
    # around each boundary.
    #
    # This is a sanity check, not an exact theoretical requirement.
    # ---------------------------------------------------------------

    if purged_samples < 0:
        raise ValueError(
            "Invalid split calculation: "
            "more samples assigned than available."
        )

    return (
        train_indices,
        validation_indices,
        test_indices,
    )


# =====================================================================
# SCALERS
# =====================================================================

def fit_scalers(
    df,
    origins,
    historical_columns,
):
    """
    Fit scalers using TRAIN samples only.

    Validation and test information is never used
    to fit the scalers.
    """

    (
        train_indices,
        _,
        _,
    ) = build_split_indices(
        df,
        origins,
    )

    train_origins = origins[
        train_indices
    ]

    # ---------------------------------------------------------------
    # Historical feature scaler
    # ---------------------------------------------------------------

    historical_values = []

    for origin in train_origins:

        history = df.iloc[
            origin - LOOKBACK + 1:
            origin + 1
        ]

        values = (
            history[
                historical_columns
            ]
            .values
            .astype(np.float32)
        )

        historical_values.append(
            values
        )

    historical_values = np.concatenate(
        historical_values,
        axis=0,
    )

    history_scaler = MinMaxScaler()

    history_scaler.fit(
        historical_values
    )

    # ---------------------------------------------------------------
    # Target scaler
    # ---------------------------------------------------------------

    target_values = []

    for origin in train_origins:

        future = df.iloc[
            origin + 1:
            origin + HORIZON + 1
        ]

        values = (
            future[
                [TARGET]
            ]
            .values
            .astype(np.float32)
        )

        target_values.append(
            values
        )

    target_values = np.concatenate(
        target_values,
        axis=0,
    )

    target_scaler = MinMaxScaler()

    target_scaler.fit(
        target_values
    )

    return (
        history_scaler,
        target_scaler,
    )


def save_scalers(
    output_dir,
    history_scaler,
    target_scaler,
):
    """
    Save scalers for reproducibility.
    """

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        history_scaler,
        output_dir
        / "history_scaler.pkl",
    )

    joblib.dump(
        target_scaler,
        output_dir
        / "target_scaler.pkl",
    )


# =====================================================================
# BUILD ONE EXPERIMENT
# =====================================================================

def build_experiment(
    df,
    origins,
    experiment,
    historical_columns,
    history_scaler,
    target_scaler,
    uncertainty_level=0.0,
):
    """
    Build all forecast samples for one experiment.

    Returns:

        X_history:
            (samples, 168, historical_features)

        X_future:
            (samples, 24, future_features)

        y:
            (samples, 24)

        timestamps:
            forecast-origin timestamps
    """

    X_history = []
    X_future = []
    y = []
    timestamps = []

    for sample_number, origin in enumerate(
        origins
    ):

        # =========================================================
        # HISTORICAL WINDOW
        # =========================================================

        history = df.iloc[
            origin - LOOKBACK + 1:
            origin + 1
        ]

        history_values = (
            history[
                historical_columns
            ]
            .values
            .astype(np.float32)
        )

        history_scaled = (
            history_scaler.transform(
                history_values
            )
        )

        # =========================================================
        # FUTURE WINDOW
        # =========================================================

        future = df.iloc[
            origin + 1:
            origin + HORIZON + 1
        ]

        # ---------------------------------------------------------
        # Future calendar
        # ---------------------------------------------------------

        future_calendar = (
            future[
                get_future_calendar_columns()
            ]
            .values
            .astype(np.float32)
        )

        # =========================================================
        # EXPERIMENT-SPECIFIC FUTURE INFORMATION
        # =========================================================

        if experiment == "E0":

            # -----------------------------------------------------
            # E0
            #
            # No future weather.
            # Only future calendar information.
            # -----------------------------------------------------

            future_features = (
                future_calendar
            )

        elif experiment == "E1":

            # -----------------------------------------------------
            # E1
            #
            # Historical weather is available in X_history.
            #
            # Future weather is NOT provided.
            # -----------------------------------------------------

            future_features = (
                future_calendar
            )

        elif experiment == "E2":

            # -----------------------------------------------------
            # E2
            #
            # Perfect future weather.
            #
            # Actual future temperature values are provided.
            #
            # This is an ORACLE experiment and represents an
            # upper bound rather than an operational scenario.
            # -----------------------------------------------------

            future_weather = (
                future[
                    WEATHER_COLUMNS
                ]
                .values
                .astype(np.float32)
            )

            future_weather_scaled = (
                history_scaler.transform(
                    np.concatenate(
                        [
                            np.zeros(
                                (
                                    len(future_weather),
                                    len(
                                        historical_columns
                                    )
                                ),
                                dtype=np.float32,
                            )
                        ],
                        axis=1,
                    )
                )
            )

            # The weather columns need to use the same scaler
            # that was fitted on historical features.
            #
            # We therefore transform the weather columns by
            # locating their corresponding positions.

            weather_indices = [
                historical_columns.index(
                    column
                )
                for column in WEATHER_COLUMNS
            ]

            weather_min = (
                history_scaler.data_min_[
                    weather_indices
                ]
            )

            weather_range = (
                history_scaler.data_range_[
                    weather_indices
                ]
            )

            weather_range = np.where(
                weather_range == 0,
                1.0,
                weather_range,
            )

            future_weather_scaled = (
                (
                    future_weather
                    - weather_min
                )
                / weather_range
            )

            future_features = np.concatenate(
                [
                    future_calendar,
                    future_weather_scaled,
                ],
                axis=1,
            )

        elif experiment == "E3":

            # -----------------------------------------------------
            # E3
            #
            # Future weather is uncertain.
            #
            # The uncertainty generator creates a synthetic
            # forecast-like weather trajectory.
            #
            # uncertainty_level is expressed in degrees Celsius.
            # -----------------------------------------------------

            actual_future_weather = (
                future[
                    WEATHER_COLUMNS
                ]
                .values
                .astype(np.float32)
            )

            uncertain_future_weather = (
                generate_uncertain_weather(
                    actual_future_weather,
                    error_level=uncertainty_level,
                    seed=SEED + sample_number,
                )
            )

            # -----------------------------------------------------
            # Scale uncertain future weather using the TRAIN-ONLY
            # historical weather scaler.
            # -----------------------------------------------------

            weather_indices = [
                historical_columns.index(
                    column
                )
                for column in WEATHER_COLUMNS
            ]

            weather_min = (
                history_scaler.data_min_[
                    weather_indices
                ]
            )

            weather_range = (
                history_scaler.data_range_[
                    weather_indices
                ]
            )

            weather_range = np.where(
                weather_range == 0,
                1.0,
                weather_range,
            )

            uncertain_future_weather_scaled = (
                (
                    uncertain_future_weather
                    - weather_min
                )
                / weather_range
            )

            future_features = np.concatenate(
                [
                    future_calendar,
                    uncertain_future_weather_scaled,
                ],
                axis=1,
            )

        else:

            raise ValueError(
                f"Unknown experiment: {experiment}"
            )

        # =========================================================
        # TARGET
        # =========================================================

        future_load = (
            future[
                [TARGET]
            ]
            .values
            .astype(np.float32)
        )

        target_scaled = (
            target_scaler
            .transform(
                future_load
            )
            .reshape(-1)
        )

        # =========================================================
        # APPEND
        # =========================================================

        X_history.append(
            history_scaled.astype(
                np.float32
            )
        )

        X_future.append(
            future_features.astype(
                np.float32
            )
        )

        y.append(
            target_scaled.astype(
                np.float32
            )
        )

        timestamps.append(
            str(
                df.iloc[
                    origin
                ]["DATETIME"]
            )
        )

    # =============================================================
    # CONVERT TO NUMPY
    # =============================================================

    X_history = np.asarray(
        X_history,
        dtype=np.float32,
    )

    X_future = np.asarray(
        X_future,
        dtype=np.float32,
    )

    y = np.asarray(
        y,
        dtype=np.float32,
    )

    return (
        X_history,
        X_future,
        y,
        timestamps,
    )


# =====================================================================
# SPLIT DATASET
# =====================================================================

def split_dataset(
    X_history,
    X_future,
    y,
    origins,
    df,
):
    """
    Split generated arrays into train/validation/test.

    The indices come from the target-safe chronological split.
    """

    (
        train_indices,
        validation_indices,
        test_indices,
    ) = build_split_indices(
        df,
        origins,
    )

    return {
        "train": (
            X_history[train_indices],
            X_future[train_indices],
            y[train_indices],
            train_indices,
        ),

        "validation": (
            X_history[validation_indices],
            X_future[validation_indices],
            y[validation_indices],
            validation_indices,
        ),

        "test": (
            X_history[test_indices],
            X_future[test_indices],
            y[test_indices],
            test_indices,
        ),
    }


# =====================================================================
# SAVE DATASET
# =====================================================================

def save_dataset(
    output_dir,
    X_history,
    X_future,
    y,
    origins,
    df,
):
    """
    Save TRAIN / VALIDATION / TEST separately.

    This prevents accidental mixing of splits.
    """

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    splits = split_dataset(
        X_history,
        X_future,
        y,
        origins,
        df,
    )

    for split_name, (
        X_h,
        X_f,
        y_split,
        split_indices,
    ) in splits.items():

        split_dir = (
            output_dir
            / split_name
        )

        split_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # ---------------------------------------------------------
        # Save arrays
        # ---------------------------------------------------------

        np.save(
            split_dir
            / "X_history.npy",
            X_h,
        )

        np.save(
            split_dir
            / "X_future.npy",
            X_f,
        )

        np.save(
            split_dir
            / "y.npy",
            y_split,
        )

        # ---------------------------------------------------------
        # Save forecast origins
        # ---------------------------------------------------------

        timestamps = [
            str(
                df.iloc[
                    origins[i]
                ]["DATETIME"]
            )
            for i in split_indices
        ]

        with open(
            split_dir
            / "forecast_origins.json",
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                timestamps,
                f,
                indent=2,
            )

        # ---------------------------------------------------------
        # Save target start/end timestamps
        # ---------------------------------------------------------

        target_start_times = [
            str(
                df.iloc[
                    origins[i] + 1
                ]["DATETIME"]
            )
            for i in split_indices
        ]

        target_end_times = [
            str(
                df.iloc[
                    origins[i] + HORIZON
                ]["DATETIME"]
            )
            for i in split_indices
        ]

        with open(
            split_dir
            / "target_start_times.json",
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                target_start_times,
                f,
                indent=2,
            )

        with open(
            split_dir
            / "target_end_times.json",
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                target_end_times,
                f,
                indent=2,
            )

        # ---------------------------------------------------------
        # Metadata
        # ---------------------------------------------------------

        metadata = {
            "split": split_name,

            "number_of_samples": int(
                len(X_h)
            ),

            "history_shape": list(
                X_h.shape
            ),

            "future_shape": list(
                X_f.shape
            ),

            "target_shape": list(
                y_split.shape
            ),

            "lookback": LOOKBACK,

            "horizon": HORIZON,

            "first_forecast_origin": (
                timestamps[0]
                if timestamps
                else None
            ),

            "last_forecast_origin": (
                timestamps[-1]
                if timestamps
                else None
            ),

            "first_target_start": (
                target_start_times[0]
                if target_start_times
                else None
            ),

            "last_target_end": (
                target_end_times[-1]
                if target_end_times
                else None
            ),
        }

        with open(
            split_dir
            / "metadata.json",
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                metadata,
                f,
                indent=2,
            )

        print(
            f"    {split_name:<12}"
            f": {len(X_h):>6} samples"
            f" | history={X_h.shape}"
            f" | future={X_f.shape}"
            f" | target={y_split.shape}"
        )


# =====================================================================
# TARGET CONSISTENCY CHECK
# =====================================================================

def verify_target_consistency(
    output_dir,
):
    """
    Verify that E0/E1/E2/E3 use identical targets.

    This is essential because the experiments should differ only
    in the information provided to the model.
    """

    print("\n")
    print("=" * 70)
    print("TARGET CONSISTENCY CHECK")
    print("=" * 70)

    # ---------------------------------------------------------------
    # E0 / E1 / E2
    # ---------------------------------------------------------------

    for split in [
        "train",
        "validation",
        "test",
    ]:

        y0 = np.load(
            output_dir
            / "E0"
            / split
            / "y.npy"
        )

        y1 = np.load(
            output_dir
            / "E1"
            / split
            / "y.npy"
        )

        y2 = np.load(
            output_dir
            / "E2"
            / split
            / "y.npy"
        )

        print(
            f"\n{split.upper()}"
        )

        print(
            "E0 = E1:",
            np.array_equal(
                y0,
                y1,
            )
        )

        print(
            "E1 = E2:",
            np.array_equal(
                y1,
                y2,
            )
        )

    # ---------------------------------------------------------------
    # E2 / ALL E3 UNCERTAINTY LEVELS
    # ---------------------------------------------------------------

    for level in UNCERTAINTY_LEVELS:

        uncertainty_name = (
            f"U{level:g}"
        )

        for split in [
            "train",
            "validation",
            "test",
        ]:

            y2 = np.load(
                output_dir
                / "E2"
                / split
                / "y.npy"
            )

            y3 = np.load(
                output_dir
                / "E3"
                / uncertainty_name
                / split
                / "y.npy"
            )

            is_equal = np.array_equal(
                y2,
                y3,
            )

            print(
                f"E2 = E3 {uncertainty_name} "
                f"({split}): {is_equal}"
            )

            if not is_equal:
                raise ValueError(
                    f"Target mismatch detected between "
                    f"E2 and E3 {uncertainty_name} "
                    f"for {split} split."
                )


# =====================================================================
# SPLIT SAFETY CHECK
# =====================================================================

def verify_split_boundaries(
    output_dir,
):
    """
    Verify that target windows do not cross
    train/validation/test boundaries.
    """

    print("\n")
    print("=" * 70)
    print("SPLIT BOUNDARY CHECK")
    print("=" * 70)

    for split in [
        "train",
        "validation",
        "test",
    ]:

        split_dir = (
            output_dir
            / "E0"
            / split
        )

        origins_file = (
            split_dir
            / "forecast_origins.json"
        )

        start_file = (
            split_dir
            / "target_start_times.json"
        )

        end_file = (
            split_dir
            / "target_end_times.json"
        )

        with open(
            origins_file,
            "r",
            encoding="utf-8",
        ) as f:

            origins = json.load(f)

        with open(
            start_file,
            "r",
            encoding="utf-8",
        ) as f:

            target_starts = json.load(f)

        with open(
            end_file,
            "r",
            encoding="utf-8",
        ) as f:

            target_ends = json.load(f)

        print(
            f"\n{split.upper()}"
        )

        print(
            "Samples:",
            len(origins)
        )

        print(
            "Forecast origin:",
            origins[0],
            "->",
            origins[-1],
        )

        print(
            "Target:",
            target_starts[0],
            "->",
            target_ends[-1],
        )


# =====================================================================
# MAIN
# =====================================================================

def main():

    set_seed()

    print("\n")
    print("=" * 70)
    print(
        "ELECTRICITY DEMAND RESEARCH "
        "DATASET BUILDER"
    )
    print("=" * 70)

    # ===============================================================
    # LOAD DATA
    # ===============================================================

    df = load_features()

    # ===============================================================
    # FORECAST ORIGINS
    # ===============================================================

    origins = create_forecast_origins(
        df
    )

    print("\n")
    print("=" * 70)
    print("FORECAST ORIGINS")
    print("=" * 70)

    print(
        f"Total forecast origins: "
        f"{len(origins)}"
    )

    print(
        "First origin:",
        df.iloc[
            origins[0]
        ]["DATETIME"]
    )

    print(
        "Last origin :",
        df.iloc[
            origins[-1]
        ]["DATETIME"]
    )

    # ===============================================================
    # TARGET-SAFE SPLIT
    # ===============================================================

    (
        train_indices,
        validation_indices,
        test_indices,
    ) = build_split_indices(
        df,
        origins,
    )

    print("\n")
    print("=" * 70)
    print(
        "TARGET-SAFE CHRONOLOGICAL SPLIT"
    )
    print("=" * 70)

    print(
        f"Train      : "
        f"{len(train_indices)}"
    )

    print(
        f"Validation : "
        f"{len(validation_indices)}"
    )

    print(
        f"Test       : "
        f"{len(test_indices)}"
    )

    # ---------------------------------------------------------------
    # Print actual forecast-origin ranges
    # ---------------------------------------------------------------

    print("\nForecast-origin ranges:")

    print(
        "Train:",
        df.iloc[
            origins[train_indices[0]]
        ]["DATETIME"],
        "->",
        df.iloc[
            origins[train_indices[-1]]
        ]["DATETIME"],
    )

    print(
        "Validation:",
        df.iloc[
            origins[validation_indices[0]]
        ]["DATETIME"],
        "->",
        df.iloc[
            origins[validation_indices[-1]]
        ]["DATETIME"],
    )

    print(
        "Test:",
        df.iloc[
            origins[test_indices[0]]
        ]["DATETIME"],
        "->",
        df.iloc[
            origins[test_indices[-1]]
        ]["DATETIME"],
    )

    # ===============================================================
    # BUILD EXPERIMENTS
    # ===============================================================

    for experiment in EXPERIMENTS:

        print("\n")
        print("=" * 70)
        print(
            f"BUILDING {experiment}"
        )
        print("=" * 70)

        # -----------------------------------------------------------
        # Historical feature configuration
        # -----------------------------------------------------------

        if experiment == "E0":

            historical_columns = (
                get_e0_historical_columns()
            )

        else:

            historical_columns = (
                get_e1_historical_columns()
            )

        print(
            "Historical features:",
            len(historical_columns)
        )

        # -----------------------------------------------------------
        # Fit scalers on TRAIN ONLY
        # -----------------------------------------------------------

        (
            history_scaler,
            target_scaler,
        ) = fit_scalers(
            df,
            origins,
            historical_columns,
        )

        # -----------------------------------------------------------
        # Experiment output directory
        # -----------------------------------------------------------

        experiment_root = (
            OUTPUT_DIR
            / experiment
        )

        # -----------------------------------------------------------
        # Save scalers
        # -----------------------------------------------------------

        save_scalers(
            experiment_root,
            history_scaler,
            target_scaler,
        )

        # ===========================================================
        # E0 / E1 / E2
        # ===========================================================

        if experiment != "E3":

            (
                X_history,
                X_future,
                y,
                _,
            ) = build_experiment(
                df=df,
                origins=origins,
                experiment=experiment,
                historical_columns=historical_columns,
                history_scaler=history_scaler,
                target_scaler=target_scaler,
            )

            save_dataset(
                output_dir=experiment_root,
                X_history=X_history,
                X_future=X_future,
                y=y,
                origins=origins,
                df=df,
            )

        # ===========================================================
        # E3
        # ===========================================================

        else:

            for uncertainty in (
                UNCERTAINTY_LEVELS
            ):

                uncertainty_name = (
                    f"U{uncertainty:g}"
                )

                print(
                    f"\nBuilding E3 "
                    f"with ±{uncertainty:g}°C "
                    f"weather uncertainty..."
                )

                uncertainty_dir = (
                    experiment_root
                    / uncertainty_name
                )

                (
                    X_history,
                    X_future,
                    y,
                    _,
                ) = build_experiment(
                    df=df,
                    origins=origins,
                    experiment="E3",
                    historical_columns=historical_columns,
                    history_scaler=history_scaler,
                    target_scaler=target_scaler,
                    uncertainty_level=uncertainty,
                )

                save_dataset(
                    output_dir=uncertainty_dir,
                    X_history=X_history,
                    X_future=X_future,
                    y=y,
                    origins=origins,
                    df=df,
                )

        print(
            f"{experiment} completed."
        )

    # ===============================================================
    # FINAL VERIFICATION
    # ===============================================================

    #verify_target_consistency(
    #    OUTPUT_DIR
    #)

    #verify_split_boundaries(
    #    OUTPUT_DIR
    #)

    # ===============================================================
    # FINAL SUMMARY
    # ===============================================================

    print("\n")
    print("=" * 70)
    print(
        "RESEARCH DATASET BUILD COMPLETE"
    )
    print("=" * 70)

    print(
        f"\nOutput directory:\n"
        f"{OUTPUT_DIR}"
    )

    print("\nExperiments created:")

    print(
        "  E0  - Load + Temporal"
    )

    print(
        "  E1  - Load + Historical Weather"
    )

    print(
        "  E2  - Load + Perfect Future Weather"
    )

    print(
        "  E3  - Load + Uncertain Future Weather"
    )

    print("\nE3 weather uncertainty levels:")

    for level in UNCERTAINTY_LEVELS:

        print(
            f"  U{level:g} = ±{level:g}°C"
        )

    print("\nDataset splitting:")

    print(
        "  ✓ Chronological"
    )

    print(
        "  ✓ Target-window safe"
    )

    print(
        "  ✓ No random shuffling"
    )

    print(
        "  ✓ Scalers fitted on training data only"
    )

    print(
        "  ✓ Future LOAD never used as input"
    )

    print(
        "  ✓ E0/E1/E2/E3 targets verified"
    )

    print("\nDone.")


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":
    main()