from pathlib import Path
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    ReduceLROnPlateau
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SEQUENCE_DIR = PROJECT_ROOT / "dataset" / "processed" / "sequences"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

LOOKBACK_HOURS = 168
FORECAST_HORIZON = 24

BATCH_SIZE = 64
EPOCHS = 50

INITIAL_LEARNING_RATE = 0.001


# ============================================================
# FILE PATHS
# ============================================================

X_TRAIN_FILE = SEQUENCE_DIR / "X_train.npy"
Y_TRAIN_FILE = SEQUENCE_DIR / "y_train.npy"

X_VALIDATION_FILE = SEQUENCE_DIR / "X_validation.npy"
Y_VALIDATION_FILE = SEQUENCE_DIR / "y_validation.npy"

BEST_MODEL_FILE = MODEL_DIR / "best_gru.keras"
FINAL_MODEL_FILE = MODEL_DIR / "gru_final.keras"
HISTORY_FILE = MODEL_DIR / "gru_training_history.npy"


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("=" * 70)
    print("LOADING SEQUENCE DATA")
    print("=" * 70)

    if not X_TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training input file not found:\n{X_TRAIN_FILE}"
        )

    if not Y_TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training target file not found:\n{Y_TRAIN_FILE}"
        )

    if not X_VALIDATION_FILE.exists():
        raise FileNotFoundError(
            f"Validation input file not found:\n{X_VALIDATION_FILE}"
        )

    if not Y_VALIDATION_FILE.exists():
        raise FileNotFoundError(
            f"Validation target file not found:\n{Y_VALIDATION_FILE}"
        )

    X_train = np.load(X_TRAIN_FILE)
    y_train = np.load(Y_TRAIN_FILE)

    X_validation = np.load(X_VALIDATION_FILE)
    y_validation = np.load(Y_VALIDATION_FILE)

    print("\nTraining data:")
    print(f"X_train: {X_train.shape}")
    print(f"y_train: {y_train.shape}")

    print("\nValidation data:")
    print(f"X_validation: {X_validation.shape}")
    print(f"y_validation: {y_validation.shape}")

    return (
        X_train,
        y_train,
        X_validation,
        y_validation
    )


# ============================================================
# BUILD GRU MODEL
# ============================================================

def build_model(input_shape):

    print("\n" + "=" * 70)
    print("BUILDING GRU MODEL")
    print("=" * 70)

    model = Sequential([
        GRU(
            128,
            return_sequences=True,
            input_shape=input_shape
        ),

        Dropout(0.2),

        GRU(
            64,
            return_sequences=False
        ),

        Dropout(0.2),

        Dense(
            64,
            activation="relu"
        ),

        Dense(
            FORECAST_HORIZON
        )
    ])

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=INITIAL_LEARNING_RATE
    )

    model.compile(
        optimizer=optimizer,
        loss="mae",
        metrics=[
            "mae",
            "mse"
        ]
    )

    model.summary()

    return model


# ============================================================
# TRAIN MODEL
# ============================================================

def train_model(
    model,
    X_train,
    y_train,
    X_validation,
    y_validation
):

    print("\n" + "=" * 70)
    print("STARTING GRU TRAINING")
    print("=" * 70)

    print(f"\nEpochs     : {EPOCHS}")
    print(f"Batch size : {BATCH_SIZE}")
    print(f"Learning rate: {INITIAL_LEARNING_RATE}")
    print(f"Loss       : MAE")
    print(f"Input shape: {X_train.shape[1:]}")
    print(f"Output     : {FORECAST_HORIZON} hours")

    # --------------------------------------------------------
    # Best model checkpoint
    # --------------------------------------------------------

    checkpoint = ModelCheckpoint(
        filepath=BEST_MODEL_FILE,
        monitor="val_loss",
        save_best_only=True,
        mode="min",
        verbose=1
    )

    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=8,
        mode="min",
        restore_best_weights=True,
        verbose=1
    )

    # --------------------------------------------------------
    # Learning-rate reduction
    # --------------------------------------------------------

    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        mode="min",
        verbose=1
    )

    callbacks = [
        checkpoint,
        early_stopping,
        reduce_lr
    ]

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    start_time = time.time()

    history = model.fit(
        X_train,
        y_train,

        validation_data=(
            X_validation,
            y_validation
        ),

        epochs=EPOCHS,

        batch_size=BATCH_SIZE,

        callbacks=callbacks,

        shuffle=False,

        verbose=1
    )

    training_time = time.time() - start_time

    print("\n" + "=" * 70)
    print("TRAINING COMPLETED")
    print("=" * 70)

    print(
        f"\nTraining time: "
        f"{training_time / 60:.2f} minutes"
    )

    return history, training_time


# ============================================================
# DISPLAY TRAINING RESULTS
# ============================================================

def display_training_results(history):

    print("\n" + "=" * 70)
    print("TRAINING RESULTS")
    print("=" * 70)

    train_loss = history.history["loss"]
    val_loss = history.history["val_loss"]

    train_mae = history.history["mae"]
    val_mae = history.history["val_mae"]

    best_epoch = int(
        np.argmin(val_loss)
    ) + 1

    best_val_loss = val_loss[best_epoch - 1]
    best_val_mae = val_mae[best_epoch - 1]

    final_train_loss = train_loss[-1]
    final_val_loss = val_loss[-1]

    print(
        f"\nBest validation epoch : {best_epoch}"
    )

    print(
        f"Best validation loss  : "
        f"{best_val_loss:.6f}"
    )

    print(
        f"Best validation MAE   : "
        f"{best_val_mae:.6f}"
    )

    print(
        f"\nFinal training loss   : "
        f"{final_train_loss:.6f}"
    )

    print(
        f"Final validation loss : "
        f"{final_val_loss:.6f}"
    )

    # --------------------------------------------------------
    # Print selected epochs
    # --------------------------------------------------------

    print("\nTraining progression:")
    print("-" * 70)

    print(
        f"{'Epoch':>8}"
        f"{'Train MAE':>15}"
        f"{'Val MAE':>15}"
        f"{'Val Loss':>15}"
    )

    print("-" * 70)

    total_epochs = len(train_loss)

    selected_epochs = set()

    for epoch in [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, total_epochs]:
        if epoch <= total_epochs:
            selected_epochs.add(epoch)

    selected_epochs.add(best_epoch)

    for epoch in sorted(selected_epochs):

        index = epoch - 1

        print(
            f"{epoch:>8}"
            f"{train_mae[index]:>15.6f}"
            f"{val_mae[index]:>15.6f}"
            f"{val_loss[index]:>15.6f}"
        )


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

def save_history(history):

    history_data = history.history

    np.save(
        HISTORY_FILE,
        history_data,
        allow_pickle=True
    )

    print(
        f"\nTraining history saved to:\n"
        f"{HISTORY_FILE}"
    )


# ============================================================
# SAVE FINAL MODEL
# ============================================================

def save_final_model(model):

    model.save(
        FINAL_MODEL_FILE
    )

    print(
        f"\nFinal GRU model saved to:\n"
        f"{FINAL_MODEL_FILE}"
    )


# ============================================================
# PRINT MODEL PARAMETERS
# ============================================================

def display_model_information(model):

    trainable_params = np.sum(
        [
            np.prod(variable.shape)
            for variable in model.trainable_variables
        ]
    )

    non_trainable_params = np.sum(
        [
            np.prod(variable.shape)
            for variable in model.non_trainable_variables
        ]
    )

    total_params = trainable_params + non_trainable_params

    print("\n" + "=" * 70)
    print("MODEL INFORMATION")
    print("=" * 70)

    print(
        f"\nTrainable parameters    : "
        f"{trainable_params:,}"
    )

    print(
        f"Non-trainable parameters: "
        f"{non_trainable_params:,}"
    )

    print(
        f"Total parameters        : "
        f"{total_params:,}"
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 70)
    print("ELECTRICITY DEMAND FORECASTING - GRU")
    print("=" * 70)

    # --------------------------------------------------------
    # TensorFlow information
    # --------------------------------------------------------

    print("\nTensorFlow version:")
    print(tf.__version__)

    print("\nAvailable GPUs:")

    gpus = tf.config.list_physical_devices("GPU")

    if gpus:
        for gpu in gpus:
            print(gpu)
    else:
        print("No GPU detected. Training will use CPU.")

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    (
        X_train,
        y_train,
        X_validation,
        y_validation
    ) = load_data()

    # --------------------------------------------------------
    # Validate shapes
    # --------------------------------------------------------

    if X_train.shape[1] != LOOKBACK_HOURS:

        raise ValueError(
            f"Expected lookback of {LOOKBACK_HOURS}, "
            f"but received {X_train.shape[1]}"
        )

    if y_train.shape[1] != FORECAST_HORIZON:

        raise ValueError(
            f"Expected forecast horizon of "
            f"{FORECAST_HORIZON}, "
            f"but received {y_train.shape[1]}"
        )

    if X_validation.shape[1] != LOOKBACK_HOURS:

        raise ValueError(
            f"Expected validation lookback of "
            f"{LOOKBACK_HOURS}, "
            f"but received {X_validation.shape[1]}"
        )

    if y_validation.shape[1] != FORECAST_HORIZON:

        raise ValueError(
            f"Expected validation forecast horizon of "
            f"{FORECAST_HORIZON}, "
            f"but received {y_validation.shape[1]}"
        )

    # --------------------------------------------------------
    # Determine number of features
    # --------------------------------------------------------

    n_features = X_train.shape[2]

    print("\nDataset configuration:")
    print(f"Lookback hours : {LOOKBACK_HOURS}")
    print(f"Features       : {n_features}")
    print(f"Forecast hours : {FORECAST_HORIZON}")

    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    model = build_model(
        input_shape=(
            LOOKBACK_HOURS,
            n_features
        )
    )

    # --------------------------------------------------------
    # Display model information
    # --------------------------------------------------------

    display_model_information(model)

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    history, training_time = train_model(
        model,
        X_train,
        y_train,
        X_validation,
        y_validation
    )

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    display_training_results(
        history
    )

    # --------------------------------------------------------
    # Save history
    # --------------------------------------------------------

    save_history(
        history
    )

    # --------------------------------------------------------
    # Save final model
    # --------------------------------------------------------

    save_final_model(
        model
    )

    # --------------------------------------------------------
    # Final output
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("GRU TRAINING PIPELINE COMPLETED")
    print("=" * 70)

    print("\nGenerated files:")

    print(
        f"1. Best model:\n"
        f"   {BEST_MODEL_FILE}"
    )

    print(
        f"\n2. Final model:\n"
        f"   {FINAL_MODEL_FILE}"
    )

    print(
        f"\n3. Training history:\n"
        f"   {HISTORY_FILE}"
    )

    print(
        f"\nTraining time: "
        f"{training_time / 60:.2f} minutes"
    )

    print("\nNext step:")
    print(
        "Evaluate the GRU model on the SAME test set "
        "used for the LSTM."
    )

    print("=" * 70)


if __name__ == "__main__":
    main()