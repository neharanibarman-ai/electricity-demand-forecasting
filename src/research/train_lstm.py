"""
Research LSTM Training
----------------------

Two-input encoder-decoder LSTM for multi-horizon
electricity demand forecasting.

Historical input:
    Previous 168 hours

Future input:
    Next 24 hours of known/available covariates

Target:
    Next 24 hours of LOAD

Experiments:
    E0
    E1
    E2
    E3/U0.5
    E3/U1
    E3/U2
    E3/U3

Important:
    The dataset has already been split chronologically
    and scalers were fitted using training data only.
"""

from pathlib import Path
import sys
import json
import argparse
import random

import numpy as np
import tensorflow as tf
import joblib

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Dropout,
    RepeatVector,
    Concatenate,
    TimeDistributed,
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
)


# =====================================================================
# PROJECT PATHS
# =====================================================================

CURRENT_FILE = Path(__file__).resolve()

RESEARCH_DIR = CURRENT_FILE.parent
SRC_DIR = RESEARCH_DIR.parent
PROJECT_ROOT = SRC_DIR.parent

sys.path.insert(0, str(PROJECT_ROOT))

from src.research.research_config import (
    RESEARCH_DIR as CONFIG_RESEARCH_DIR,
    LOOKBACK,
    HORIZON,
    SEED,
)


# =====================================================================
# CONFIGURATION
# =====================================================================

RESEARCH_OUTPUT_DIR = CONFIG_RESEARCH_DIR

MODEL_OUTPUT_DIR = (
    PROJECT_ROOT
    / "models"
    / "research"
)

RESULT_OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "research"
    / "lstm"
)

DEFAULT_EPOCHS = 50
DEFAULT_BATCH_SIZE = 64

LEARNING_RATE = 0.001

LSTM_UNITS_ENCODER_1 = 128
LSTM_UNITS_ENCODER_2 = 64
LSTM_UNITS_DECODER = 64

DROPOUT_RATE = 0.20

PATIENCE = 8
LR_PATIENCE = 4


# =====================================================================
# REPRODUCIBILITY
# =====================================================================

def set_seed(seed=SEED):

    random.seed(seed)

    np.random.seed(seed)

    tf.random.set_seed(seed)

    # Try deterministic TensorFlow operations where supported.
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


# =====================================================================
# ARGUMENTS
# =====================================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description=(
            "Train research encoder-decoder LSTM "
            "for electricity demand forecasting."
        )
    )

    parser.add_argument(
        "--experiment",
        type=str,
        required=True,
        choices=["E0", "E1", "E2", "E3"],
        help="Research experiment to train.",
    )
    
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional separate name for model and result outputs.",
    )

    parser.add_argument(
        "--uncertainty",
        type=float,
        default=None,
        help=(
            "E3 uncertainty level in degrees Celsius. "
            "Required only for E3."
        ),
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Random seed for reproducible training.",
    )

    return parser.parse_args()


# =====================================================================
# EXPERIMENT DIRECTORY
# =====================================================================

def get_experiment_directory(
    experiment,
    uncertainty=None,
):

    if experiment == "E3":

        if uncertainty is None:
            raise ValueError(
                "E3 requires --uncertainty."
            )

        uncertainty_name = (
            f"U{uncertainty:g}"
        )

        return (
                    PROJECT_ROOT
                    / "dataset"
                    / "processed"
                    / "research_e3_fixed"
                    / "E3"
                    / uncertainty_name
                )

    return (
        RESEARCH_OUTPUT_DIR
        / experiment
    )


def get_experiment_name(
    experiment,
    uncertainty=None,
):

    if experiment == "E3":

        return (
            f"E3_U{uncertainty:g}"
        )

    return experiment


# =====================================================================
# LOAD DATA
# =====================================================================

def load_split(
    experiment_dir,
    split,
):

    split_dir = (
        experiment_dir
        / split
    )

    history_file = (
        split_dir
        / "X_history.npy"
    )

    future_file = (
        split_dir
        / "X_future.npy"
    )

    target_file = (
        split_dir
        / "y.npy"
    )

    if not history_file.exists():
        raise FileNotFoundError(
            f"Missing file:\n{history_file}"
        )

    if not future_file.exists():
        raise FileNotFoundError(
            f"Missing file:\n{future_file}"
        )

    if not target_file.exists():
        raise FileNotFoundError(
            f"Missing file:\n{target_file}"
        )

    X_history = np.load(
        history_file
    )

    X_future = np.load(
        future_file
    )

    y = np.load(
        target_file
    )

    return (
        X_history.astype(np.float32),
        X_future.astype(np.float32),
        y.astype(np.float32),
    )


# =====================================================================
# DATA SUMMARY
# =====================================================================

def print_dataset_summary(
    experiment_name,
    train_data,
    validation_data,
    test_data,
):

    X_history_train, X_future_train, y_train = (
        train_data
    )

    X_history_val, X_future_val, y_val = (
        validation_data
    )

    X_history_test, X_future_test, y_test = (
        test_data
    )

    print()
    print("=" * 70)
    print("DATASET SUMMARY")
    print("=" * 70)

    print(
        f"Experiment: {experiment_name}"
    )

    print()

    print(
        "TRAIN"
    )

    print(
        f"  History : {X_history_train.shape}"
    )

    print(
        f"  Future  : {X_future_train.shape}"
    )

    print(
        f"  Target  : {y_train.shape}"
    )

    print()

    print(
        "VALIDATION"
    )

    print(
        f"  History : {X_history_val.shape}"
    )

    print(
        f"  Future  : {X_future_val.shape}"
    )

    print(
        f"  Target  : {y_val.shape}"
    )

    print()

    print(
        "TEST"
    )

    print(
        f"  History : {X_history_test.shape}"
    )

    print(
        f"  Future  : {X_future_test.shape}"
    )

    print(
        f"  Target  : {y_test.shape}"
    )

    # ---------------------------------------------------------------
    # Shape validation
    # ---------------------------------------------------------------

    if X_history_train.shape[1] != LOOKBACK:
        raise ValueError(
            "Unexpected historical lookback."
        )

    if X_future_train.shape[1] != HORIZON:
        raise ValueError(
            "Unexpected future horizon."
        )

    if y_train.shape[1] != HORIZON:
        raise ValueError(
            "Unexpected target horizon."
        )

    if X_history_train.shape[0] != y_train.shape[0]:
        raise ValueError(
            "Training history/target sample mismatch."
        )

    if X_future_train.shape[0] != y_train.shape[0]:
        raise ValueError(
            "Training future/target sample mismatch."
        )

    if X_history_val.shape[0] != y_val.shape[0]:
        raise ValueError(
            "Validation history/target sample mismatch."
        )

    if X_future_val.shape[0] != y_val.shape[0]:
        raise ValueError(
            "Validation future/target sample mismatch."
        )

    if X_history_test.shape[0] != y_test.shape[0]:
        raise ValueError(
            "Test history/target sample mismatch."
        )

    if X_future_test.shape[0] != y_test.shape[0]:
        raise ValueError(
            "Test future/target sample mismatch."
        )

    print()
    print(
        "Shape validation: PASS"
    )


# =====================================================================
# BUILD MODEL
# =====================================================================

def build_lstm_model(
    history_shape,
    future_shape,
):

    history_input = Input(
        shape=history_shape,
        name="historical_input",
    )

    future_input = Input(
        shape=future_shape,
        name="future_input",
    )

    # ===============================================================
    # ENCODER
    # ===============================================================

    encoder_output = LSTM(
        LSTM_UNITS_ENCODER_1,
        return_sequences=True,
        name="encoder_lstm_1",
    )(
        history_input
    )

    encoder_output = Dropout(
        DROPOUT_RATE,
        name="encoder_dropout",
    )(
        encoder_output
    )

    encoder_output, state_h, state_c = LSTM(
        LSTM_UNITS_ENCODER_2,
        return_state=True,
        name="encoder_lstm_2",
    )(
        encoder_output
    )

    encoder_context = Dropout(
        DROPOUT_RATE,
        name="context_dropout",
    )(
        encoder_output
    )

    # ===============================================================
    # REPEAT CONTEXT FOR 24 FUTURE STEPS
    # ===============================================================

    repeated_context = RepeatVector(
        HORIZON,
        name="repeat_context",
    )(
        encoder_context
    )

    # ===============================================================
    # FUTURE COVARIATES + HISTORICAL CONTEXT
    # ===============================================================

    decoder_input = Concatenate(
        axis=-1,
        name="decoder_input",
    )(
        [
            repeated_context,
            future_input,
        ]
    )

    # ===============================================================
    # DECODER
    # ===============================================================

    decoder_output = LSTM(
        LSTM_UNITS_DECODER,
        return_sequences=True,
        name="decoder_lstm",
    )(
        decoder_input
    )

    decoder_output = Dropout(
        DROPOUT_RATE,
        name="decoder_dropout",
    )(
        decoder_output
    )

    # ===============================================================
    # OUTPUT
    # ===============================================================

    output = TimeDistributed(
        Dense(1),
        name="load_forecast",
    )(
        decoder_output
    )

    output = tf.keras.layers.Reshape(
        (HORIZON,),
        name="forecast_output",
    )(
        output
    )

    model = Model(
        inputs=[
            history_input,
            future_input,
        ],
        outputs=output,
        name="Research_LSTM",
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=LEARNING_RATE
    )

    model.compile(
        optimizer=optimizer,
        loss="mae",
        metrics=[
            tf.keras.metrics.MeanAbsoluteError(
                name="mae"
            ),
            tf.keras.metrics.RootMeanSquaredError(
                name="rmse"
            ),
        ],
    )

    return model


# =====================================================================
# LOAD TARGET SCALER
# =====================================================================

def load_target_scaler(
    experiment_dir,
):

    scaler_file = (
        experiment_dir
        / "target_scaler.pkl"
    )

    if not scaler_file.exists():
        raise FileNotFoundError(
            f"Target scaler not found:\n{scaler_file}"
        )

    return joblib.load(
        scaler_file
    )


# =====================================================================
# INVERSE TRANSFORM
# =====================================================================

def inverse_transform_targets(
    values,
    scaler,
):

    original_shape = values.shape

    flattened = (
        values
        .reshape(-1, 1)
    )

    restored = (
        scaler
        .inverse_transform(
            flattened
        )
        .reshape(original_shape)
    )

    return restored


# =====================================================================
# EVALUATION METRICS
# =====================================================================

def calculate_metrics(
    y_true,
    y_pred,
):

    epsilon = 1e-8

    error = (
        y_pred - y_true
    )

    absolute_error = np.abs(
        error
    )

    squared_error = (
        error ** 2
    )

    mae = np.mean(
        absolute_error
    )

    rmse = np.sqrt(
        np.mean(
            squared_error
        )
    )

    mape = np.mean(
        (
            absolute_error
            / (
                np.abs(y_true)
                + epsilon
            )
        )
    ) * 100.0

    smape = np.mean(
        2.0
        * absolute_error
        / (
            np.abs(y_true)
            + np.abs(y_pred)
            + epsilon
        )
    ) * 100.0

    ss_res = np.sum(
        squared_error
    )

    ss_tot = np.sum(
        (
            y_true
            - np.mean(y_true)
        ) ** 2
    )

    r2 = (
        1.0
        - (
            ss_res
            / (
                ss_tot
                + epsilon
            )
        )
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE": float(mape),
        "sMAPE": float(smape),
        "R2": float(r2),
    }


# =====================================================================
# HORIZON METRICS
# =====================================================================

def calculate_horizon_metrics(
    y_true,
    y_pred,
):

    horizon_results = {}

    requested_horizons = [
        1,
        6,
        12,
        24,
    ]

    for horizon in requested_horizons:

        index = horizon - 1

        metrics = calculate_metrics(
            y_true[:, index],
            y_pred[:, index],
        )

        horizon_results[
            f"{horizon}h"
        ] = metrics

    return horizon_results


# =====================================================================
# SAVE PREDICTIONS
# =====================================================================

def save_predictions(
    output_dir,
    y_true,
    y_pred,
):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        output_dir
        / "y_true.npy",
        y_true,
    )

    np.save(
        output_dir
        / "y_pred.npy",
        y_pred,
    )


# =====================================================================
# TRAINING
# =====================================================================

def train_model(
    model,
    train_data,
    validation_data,
    experiment_name,
    epochs,
    batch_size,
):

    X_history_train, X_future_train, y_train = (
        train_data
    )

    X_history_val, X_future_val, y_val = (
        validation_data
    )

    model_output_dir = (
        MODEL_OUTPUT_DIR
        / experiment_name
    )

    result_output_dir = (
        RESULT_OUTPUT_DIR
        / experiment_name
    )

    model_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_file = (
        model_output_dir
        / "best_model.keras"
    )

    callbacks = [

        EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=LR_PATIENCE,
            min_lr=1e-6,
            verbose=1,
        ),

        ModelCheckpoint(
            filepath=checkpoint_file,
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
    ]

    print()
    print("=" * 70)
    print("MODEL ARCHITECTURE")
    print("=" * 70)

    model.summary()

    print()
    print("=" * 70)
    print("TRAINING")
    print("=" * 70)

    print(
        f"Epochs     : {epochs}"
    )

    print(
        f"Batch size : {batch_size}"
    )

    print(
        f"Learning rate: {LEARNING_RATE}"
    )

    print()

    history = model.fit(
        [
            X_history_train,
            X_future_train,
        ],
        y_train,
        validation_data=(
            [
                X_history_val,
                X_future_val,
            ],
            y_val,
        ),
        epochs=epochs,
        batch_size=batch_size,
        shuffle=False,
        callbacks=callbacks,
        verbose=1,
    )

    # Save training history
    history_path = (
        result_output_dir
        / "training_history.json"
    )

    with open(
        history_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            {
                key: [
                    float(value)
                    for value in values
                ]
                for key, values
                in history.history.items()
            },
            f,
            indent=2,
        )

    return checkpoint_file


# =====================================================================
# EVALUATE MODEL
# =====================================================================

def evaluate_model(
    model,
    test_data,
    target_scaler,
    experiment_name,
):

    X_history_test, X_future_test, y_test = (
        test_data
    )

    print()
    print("=" * 70)
    print("TEST EVALUATION")
    print("=" * 70)

    y_pred_scaled = model.predict(
        [
            X_history_test,
            X_future_test,
        ],
        batch_size=256,
        verbose=1,
    )

    # ---------------------------------------------------------------
    # Convert scaled values back to actual LOAD
    # ---------------------------------------------------------------

    y_true = inverse_transform_targets(
        y_test,
        target_scaler,
    )

    y_pred = inverse_transform_targets(
        y_pred_scaled,
        target_scaler,
    )

    # ---------------------------------------------------------------
    # Overall metrics
    # ---------------------------------------------------------------

    overall_metrics = calculate_metrics(
        y_true,
        y_pred,
    )

    # ---------------------------------------------------------------
    # Horizon metrics
    # ---------------------------------------------------------------

    horizon_metrics = calculate_horizon_metrics(
        y_true,
        y_pred,
    )

    # ---------------------------------------------------------------
    # Save results
    # ---------------------------------------------------------------

    result_output_dir = (
        RESULT_OUTPUT_DIR
        / experiment_name
    )

    result_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_predictions(
        result_output_dir,
        y_true,
        y_pred,
    )

    results = {
        "experiment": experiment_name,
        "overall_metrics": overall_metrics,
        "horizon_metrics": horizon_metrics,
    }

    results_file = (
        result_output_dir
        / "metrics.json"
    )

    with open(
        results_file,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            results,
            f,
            indent=2,
        )

    # ---------------------------------------------------------------
    # Print overall results
    # ---------------------------------------------------------------

    print()
    print(
        "OVERALL TEST METRICS"
    )

    print(
        f"MAE   : {overall_metrics['MAE']:.4f}"
    )

    print(
        f"RMSE  : {overall_metrics['RMSE']:.4f}"
    )

    print(
        f"MAPE  : {overall_metrics['MAPE']:.4f}%"
    )

    print(
        f"sMAPE : {overall_metrics['sMAPE']:.4f}%"
    )

    print(
        f"R²    : {overall_metrics['R2']:.4f}"
    )

    # ---------------------------------------------------------------
    # Print horizon results
    # ---------------------------------------------------------------

    print()
    print(
        "HORIZON-SPECIFIC RESULTS"
    )

    print(
        "-" * 70
    )

    print(
        f"{'Horizon':<10}"
        f"{'MAE':>12}"
        f"{'RMSE':>12}"
        f"{'MAPE':>12}"
        f"{'sMAPE':>12}"
        f"{'R²':>12}"
    )

    print(
        "-" * 70
    )

    for horizon, metrics in (
        horizon_metrics.items()
    ):

        print(
            f"{horizon:<10}"
            f"{metrics['MAE']:>12.4f}"
            f"{metrics['RMSE']:>12.4f}"
            f"{metrics['MAPE']:>12.4f}"
            f"{metrics['sMAPE']:>12.4f}"
            f"{metrics['R2']:>12.4f}"
        )

    print(
        "-" * 70
    )

    return results


# =====================================================================
# MAIN
# =====================================================================

def main():

    args = parse_arguments()

    set_seed(args.seed)

    # ---------------------------------------------------------------
    # Validate arguments
    # ---------------------------------------------------------------

    if args.experiment == "E3":

        if args.uncertainty is None:
            raise ValueError(
                "For E3 you must provide "
                "--uncertainty."
            )

        allowed_levels = [
            0.0,
            0.5,
            1.0,
            2.0,
            3.0,
        ]

        if args.uncertainty not in allowed_levels:
            raise ValueError(
                "Invalid E3 uncertainty level. "
                f"Choose from {allowed_levels}."
            )

    # ---------------------------------------------------------------
    # Experiment name
    # ---------------------------------------------------------------

    experiment_name = (
        args.run_name
        if args.run_name
        else get_experiment_name(
            args.experiment,
            args.uncertainty,
        )
    )

    experiment_dir = (
        get_experiment_directory(
            args.experiment,
            args.uncertainty,
        )
    )

    print()
    print("=" * 70)
    print(
        "ELECTRICITY DEMAND RESEARCH"
    )
    print(
        "LSTM TRAINING"
    )
    print("=" * 70)

    print(
        f"Experiment: {experiment_name}"
    )

    print(
        f"Dataset directory:\n"
        f"{experiment_dir}"
    )

    # ---------------------------------------------------------------
    # Load data
    # ---------------------------------------------------------------

    train_data = load_split(
        experiment_dir,
        "train",
    )

    validation_data = load_split(
        experiment_dir,
        "validation",
    )

    test_data = load_split(
        experiment_dir,
        "test",
    )

    print_dataset_summary(
        experiment_name,
        train_data,
        validation_data,
        test_data,
    )

    # ---------------------------------------------------------------
    # Target scaler
    # ---------------------------------------------------------------

    # E3 shares the train-only target scaler across uncertainty levels.
    # The scaler is stored at E3\target_scaler.pkl.
    scaler_dir = (
        experiment_dir.parent
        if args.experiment == "E3"
        else experiment_dir
    )

    target_scaler = load_target_scaler(
        scaler_dir
    )

    # ---------------------------------------------------------------
    # Model
    # ---------------------------------------------------------------

    X_history_train = train_data[0]
    X_future_train = train_data[1]

    model = build_lstm_model(
        history_shape=(
            X_history_train.shape[1],
            X_history_train.shape[2],
        ),
        future_shape=(
            X_future_train.shape[1],
            X_future_train.shape[2],
        ),
    )

    # ---------------------------------------------------------------
    # Train
    # ---------------------------------------------------------------

    best_model_file = train_model(
        model=model,
        train_data=train_data,
        validation_data=validation_data,
        experiment_name=experiment_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )

    # ---------------------------------------------------------------
    # Load best model
    # ---------------------------------------------------------------

    print()
    print(
        "Loading best checkpoint:"
    )

    print(
        best_model_file
    )

    best_model = tf.keras.models.load_model(
        best_model_file
    )

    # ---------------------------------------------------------------
    # Test
    # ---------------------------------------------------------------

    evaluate_model(
        model=best_model,
        test_data=test_data,
        target_scaler=target_scaler,
        experiment_name=experiment_name,
    )

    print()
    print("=" * 70)
    print(
        "LSTM TRAINING COMPLETE"
    )
    print("=" * 70)

    print(
        f"Model:\n{best_model_file}"
    )

    print(
        f"\nResults:\n"
        f"{RESULT_OUTPUT_DIR / experiment_name}"
    )

    print()
    print("Done.")


# =====================================================================
# ENTRY POINT
# =====================================================================

if __name__ == "__main__":
    main()