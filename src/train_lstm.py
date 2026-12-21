import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Input,
    LSTM,
    Dense,
    Dropout,
)
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint,
)
from tensorflow.keras.optimizers import Adam


# ============================================================
# Make src directory importable
# ============================================================

SRC_DIR = Path(__file__).resolve().parent

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from config import PROCESSED_DIR


# ============================================================
# Configuration
# ============================================================

SEQUENCE_DIR = (
    PROCESSED_DIR / "sequences"
)

MODEL_DIR = (
    Path(__file__).resolve().parent.parent
    / "outputs"
    / "models"
)

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# Reproducibility
# ============================================================

SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# Training configuration
# ============================================================

EPOCHS = 50

BATCH_SIZE = 64

LEARNING_RATE = 0.001


# ============================================================
# Load sequence data
# ============================================================

def load_data():

    print("==========================================")
    print("LOADING LSTM DATA")
    print("==========================================")

    X_train = np.load(
        SEQUENCE_DIR / "X_train.npy"
    )

    y_train = np.load(
        SEQUENCE_DIR / "y_train.npy"
    )

    X_validation = np.load(
        SEQUENCE_DIR / "X_validation.npy"
    )

    y_validation = np.load(
        SEQUENCE_DIR / "y_validation.npy"
    )

    print(
        f"\nX_train: {X_train.shape}"
    )

    print(
        f"y_train: {y_train.shape}"
    )

    print(
        f"X_validation: "
        f"{X_validation.shape}"
    )

    print(
        f"y_validation: "
        f"{y_validation.shape}"
    )

    return (
        X_train,
        y_train,
        X_validation,
        y_validation
    )


# ============================================================
# Build LSTM model
# ============================================================

def build_model(
    input_shape,
    forecast_horizon
):

    print("\n==========================================")
    print("BUILDING LSTM MODEL")
    print("==========================================")

    model = Sequential(
        [

            # ------------------------------------------------
            # Input
            # ------------------------------------------------

            Input(
                shape=input_shape
            ),

            # ------------------------------------------------
            # First LSTM
            # ------------------------------------------------

            LSTM(
                128,
                return_sequences=True
            ),

            Dropout(0.2),

            # ------------------------------------------------
            # Second LSTM
            # ------------------------------------------------

            LSTM(
                64,
                return_sequences=False
            ),

            Dropout(0.2),

            # ------------------------------------------------
            # Dense layer
            # ------------------------------------------------

            Dense(
                64,
                activation="relu"
            ),

            # ------------------------------------------------
            # 24-hour output
            # ------------------------------------------------

            Dense(
                forecast_horizon
            ),
        ]
    )

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = Adam(
        learning_rate=LEARNING_RATE
    )

    model.compile(
        optimizer=optimizer,
        loss="mae",
        metrics=[
            "mae",
            "mse"
        ]
    )

    return model


# ============================================================
# Main training function
# ============================================================

def train():

    print("==========================================")
    print("ELECTRICITY DEMAND LSTM TRAINING")
    print("==========================================")

    # ========================================================
    # Load data
    # ========================================================

    (
        X_train,
        y_train,
        X_validation,
        y_validation
    ) = load_data()

    # ========================================================
    # Determine shape
    # ========================================================

    input_shape = (
        X_train.shape[1],
        X_train.shape[2]
    )

    forecast_horizon = (
        y_train.shape[1]
    )

    print(
        f"\nInput shape: {input_shape}"
    )

    print(
        f"Forecast horizon: "
        f"{forecast_horizon}"
    )

    # ========================================================
    # Build model
    # ========================================================

    model = build_model(
        input_shape,
        forecast_horizon
    )

    # ========================================================
    # Display model
    # ========================================================

    print("\n==========================================")
    print("MODEL SUMMARY")
    print("==========================================")

    model.summary()

    # ========================================================
    # Callbacks
    # ========================================================

    best_model_path = (
        MODEL_DIR / "best_lstm.keras"
    )

    callbacks = [

        # ----------------------------------------------------
        # Save best model
        # ----------------------------------------------------

        ModelCheckpoint(
            filepath=str(
                best_model_path
            ),
            monitor="val_loss",
            save_best_only=True,
            mode="min",
            verbose=1
        ),

        # ----------------------------------------------------
        # Stop when validation stops improving
        # ----------------------------------------------------

        EarlyStopping(
            monitor="val_loss",
            patience=8,
            mode="min",
            restore_best_weights=True,
            verbose=1
        ),

        # ----------------------------------------------------
        # Reduce learning rate
        # ----------------------------------------------------

        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            mode="min",
            verbose=1
        ),
    ]

    # ========================================================
    # Train
    # ========================================================

    print("\n==========================================")
    print("STARTING TRAINING")
    print("==========================================")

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

        verbose=1,

        shuffle=False
    )

    # ========================================================
    # Save final model
    # ========================================================

    final_model_path = (
        MODEL_DIR / "lstm_final.keras"
    )

    model.save(
        final_model_path
    )

    # ========================================================
    # Save training history
    # ========================================================

    history_path = (
        MODEL_DIR / "training_history.npy"
    )

    np.save(
        history_path,
        history.history,
        allow_pickle=True
    )

    # ========================================================
    # Training complete
    # ========================================================

    print("\n==========================================")
    print("TRAINING COMPLETE")
    print("==========================================")

    print(
        f"\nBest model:\n"
        f"{best_model_path}"
    )

    print(
        f"\nFinal model:\n"
        f"{final_model_path}"
    )

    print(
        f"\nTraining history:\n"
        f"{history_path}"
    )

    print(
        f"\nEpochs completed: "
        f"{len(history.history['loss'])}"
    )

    print(
        "\nBest validation loss:"
    )

    print(
        min(
            history.history[
                "val_loss"
            ]
        )
    )


# ============================================================
# Run
# ============================================================

if __name__ == "__main__":
    train()