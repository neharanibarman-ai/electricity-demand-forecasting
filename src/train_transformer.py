from pathlib import Path
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    Input,
    Dense,
    Dropout,
    LayerNormalization,
    MultiHeadAttention,
    GlobalAveragePooling1D
)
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

# Transformer configuration
D_MODEL = 64
NUM_HEADS = 4
FF_DIM = 128

DROPOUT_RATE = 0.2


# ============================================================
# FILE PATHS
# ============================================================

X_TRAIN_FILE = SEQUENCE_DIR / "X_train.npy"
Y_TRAIN_FILE = SEQUENCE_DIR / "y_train.npy"

X_VALIDATION_FILE = SEQUENCE_DIR / "X_validation.npy"
Y_VALIDATION_FILE = SEQUENCE_DIR / "y_validation.npy"

BEST_MODEL_FILE = (
    MODEL_DIR / "best_transformer.keras"
)

FINAL_MODEL_FILE = (
    MODEL_DIR / "transformer_final.keras"
)

HISTORY_FILE = (
    MODEL_DIR / "transformer_training_history.npy"
)


# ============================================================
# LOAD DATA
# ============================================================

def load_data():

    print("=" * 70)
    print("LOADING SEQUENCE DATA")
    print("=" * 70)

    required_files = [
        X_TRAIN_FILE,
        Y_TRAIN_FILE,
        X_VALIDATION_FILE,
        Y_VALIDATION_FILE
    ]

    for file_path in required_files:

        if not file_path.exists():

            raise FileNotFoundError(
                f"\nRequired file not found:\n"
                f"{file_path}"
            )

    X_train = np.load(
        X_TRAIN_FILE
    )

    y_train = np.load(
        Y_TRAIN_FILE
    )

    X_validation = np.load(
        X_VALIDATION_FILE
    )

    y_validation = np.load(
        Y_VALIDATION_FILE
    )

    print("\nTraining data:")
    print(
        f"X_train: {X_train.shape}"
    )

    print(
        f"y_train: {y_train.shape}"
    )

    print("\nValidation data:")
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
# POSITIONAL ENCODING
# ============================================================

class PositionalEmbedding(tf.keras.layers.Layer):

    def __init__(
        self,
        sequence_length,
        d_model,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.sequence_length = sequence_length
        self.d_model = d_model

        self.projection = Dense(
            d_model
        )

    def build(self, input_shape):

        self.position_embedding = self.add_weight(
            name="position_embedding",
            shape=(
                self.sequence_length,
                self.d_model
            ),
            initializer="random_normal",
            trainable=True
        )

        super().build(
            input_shape
        )

    def call(self, inputs):

        x = self.projection(
            inputs
        )

        return (
            x + self.position_embedding
        )

    def get_config(self):

        config = super().get_config()

        config.update({
            "sequence_length":
                self.sequence_length,
            "d_model":
                self.d_model
        })

        return config


# ============================================================
# TRANSFORMER ENCODER BLOCK
# ============================================================

class TransformerEncoder(
    tf.keras.layers.Layer
):

    def __init__(
        self,
        d_model,
        num_heads,
        ff_dim,
        dropout_rate=0.2,
        **kwargs
    ):

        super().__init__(
            **kwargs
        )

        self.d_model = d_model
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate

        self.attention = MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=dropout_rate
        )

        self.feed_forward = tf.keras.Sequential([
            Dense(
                ff_dim,
                activation="relu"
            ),

            Dropout(
                dropout_rate
            ),

            Dense(
                d_model
            )
        ])

        self.layer_norm_1 = (
            LayerNormalization(
                epsilon=1e-6
            )
        )

        self.layer_norm_2 = (
            LayerNormalization(
                epsilon=1e-6
            )
        )

        self.dropout_1 = Dropout(
            dropout_rate
        )

        self.dropout_2 = Dropout(
            dropout_rate
        )

    def call(
        self,
        inputs,
        training=None
    ):

        # ----------------------------------------------------
        # Multi-head self-attention
        # ----------------------------------------------------

        normalized_inputs = (
            self.layer_norm_1(
                inputs
            )
        )

        attention_output = (
            self.attention(
                normalized_inputs,
                normalized_inputs,
                training=training
            )
        )

        attention_output = (
            self.dropout_1(
                attention_output,
                training=training
            )
        )

        attention_output = (
            inputs + attention_output
        )

        # ----------------------------------------------------
        # Feed-forward network
        # ----------------------------------------------------

        normalized_attention = (
            self.layer_norm_2(
                attention_output
            )
        )

        feed_forward_output = (
            self.feed_forward(
                normalized_attention,
                training=training
            )
        )

        feed_forward_output = (
            self.dropout_2(
                feed_forward_output,
                training=training
            )
        )

        output = (
            attention_output
            + feed_forward_output
        )

        return output

    def get_config(self):

        config = super().get_config()

        config.update({
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "dropout_rate": self.dropout_rate
        })

        return config


# ============================================================
# BUILD TRANSFORMER MODEL
# ============================================================

def build_model(
    input_shape
):

    print("\n" + "=" * 70)
    print("BUILDING TRANSFORMER MODEL")
    print("=" * 70)

    inputs = Input(
        shape=input_shape,
        name="input_sequence"
    )

    # --------------------------------------------------------
    # Project 47 input features into Transformer dimension
    # --------------------------------------------------------

    x = PositionalEmbedding(
        sequence_length=LOOKBACK_HOURS,
        d_model=D_MODEL,
        name="positional_embedding"
    )(inputs)

    # --------------------------------------------------------
    # Transformer Encoder Block 1
    # --------------------------------------------------------

    x = TransformerEncoder(
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        ff_dim=FF_DIM,
        dropout_rate=DROPOUT_RATE,
        name="transformer_encoder_1"
    )(x)

    # --------------------------------------------------------
    # Transformer Encoder Block 2
    # --------------------------------------------------------

    x = TransformerEncoder(
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        ff_dim=FF_DIM,
        dropout_rate=DROPOUT_RATE,
        name="transformer_encoder_2"
    )(x)

    # --------------------------------------------------------
    # Normalize
    # --------------------------------------------------------

    x = LayerNormalization(
        epsilon=1e-6,
        name="final_layer_norm"
    )(x)

    # --------------------------------------------------------
    # Aggregate 168 time steps
    # --------------------------------------------------------

    x = GlobalAveragePooling1D(
        name="global_average_pooling"
    )(x)

    # --------------------------------------------------------
    # Dense prediction head
    # --------------------------------------------------------

    x = Dense(
        128,
        activation="relu",
        name="dense_128"
    )(x)

    x = Dropout(
        DROPOUT_RATE,
        name="output_dropout"
    )(x)

    x = Dense(
        64,
        activation="relu",
        name="dense_64"
    )(x)

    outputs = Dense(
        FORECAST_HORIZON,
        name="forecast_output"
    )(x)

    model = Model(
        inputs=inputs,
        outputs=outputs,
        name="ElectricityDemandTransformer"
    )

    # --------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=INITIAL_LEARNING_RATE
    )

    # --------------------------------------------------------
    # Compile
    # --------------------------------------------------------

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
    print("STARTING TRANSFORMER TRAINING")
    print("=" * 70)

    print(
        f"\nEpochs       : {EPOCHS}"
    )

    print(
        f"Batch size   : {BATCH_SIZE}"
    )

    print(
        f"Learning rate: "
        f"{INITIAL_LEARNING_RATE}"
    )

    print(
        f"Loss         : MAE"
    )

    print(
        f"Input shape  : "
        f"{X_train.shape[1:]}"
    )

    print(
        f"Output       : "
        f"{FORECAST_HORIZON} hours"
    )

    print(
        f"\nTransformer configuration:"
    )

    print(
        f"D_MODEL      : {D_MODEL}"
    )

    print(
        f"NUM_HEADS    : {NUM_HEADS}"
    )

    print(
        f"FF_DIM       : {FF_DIM}"
    )

    print(
        f"DROPOUT      : {DROPOUT_RATE}"
    )

    # --------------------------------------------------------
    # Best checkpoint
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
    # Learning rate reduction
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
    # Start timer
    # --------------------------------------------------------

    start_time = time.time()

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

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

    training_time = (
        time.time() - start_time
    )

    print("\n" + "=" * 70)
    print("TRANSFORMER TRAINING COMPLETED")
    print("=" * 70)

    print(
        f"\nTraining time: "
        f"{training_time / 60:.2f} minutes"
    )

    return (
        history,
        training_time
    )


# ============================================================
# DISPLAY TRAINING RESULTS
# ============================================================

def display_training_results(
    history
):

    print("\n" + "=" * 70)
    print("TRANSFORMER TRAINING RESULTS")
    print("=" * 70)

    train_loss = (
        history.history["loss"]
    )

    val_loss = (
        history.history["val_loss"]
    )

    train_mae = (
        history.history["mae"]
    )

    val_mae = (
        history.history["val_mae"]
    )

    # --------------------------------------------------------
    # Best epoch
    # --------------------------------------------------------

    best_epoch = (
        int(
            np.argmin(val_loss)
        )
        + 1
    )

    best_val_loss = (
        val_loss[
            best_epoch - 1
        ]
    )

    best_val_mae = (
        val_mae[
            best_epoch - 1
        ]
    )

    print(
        f"\nBest validation epoch : "
        f"{best_epoch}"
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
        f"{train_loss[-1]:.6f}"
    )

    print(
        f"Final validation loss : "
        f"{val_loss[-1]:.6f}"
    )

    # --------------------------------------------------------
    # Progression
    # --------------------------------------------------------

    print(
        "\nTraining progression:"
    )

    print(
        "-" * 70
    )

    print(
        f"{'Epoch':>8}"
        f"{'Train MAE':>15}"
        f"{'Val MAE':>15}"
        f"{'Val Loss':>15}"
    )

    print(
        "-" * 70
    )

    total_epochs = len(
        train_loss
    )

    selected_epochs = set()

    for epoch in [
        1,
        5,
        10,
        15,
        20,
        25,
        30,
        35,
        40,
        45,
        total_epochs
    ]:

        if epoch <= total_epochs:
            selected_epochs.add(
                epoch
            )

    selected_epochs.add(
        best_epoch
    )

    for epoch in sorted(
        selected_epochs
    ):

        index = epoch - 1

        print(
            f"{epoch:>8}"
            f"{train_mae[index]:>15.6f}"
            f"{val_mae[index]:>15.6f}"
            f"{val_loss[index]:>15.6f}"
        )


# ============================================================
# SAVE HISTORY
# ============================================================

def save_history(
    history
):

    np.save(
        HISTORY_FILE,
        history.history,
        allow_pickle=True
    )

    print(
        f"\nTraining history saved to:\n"
        f"{HISTORY_FILE}"
    )


# ============================================================
# SAVE FINAL MODEL
# ============================================================

def save_final_model(
    model
):

    model.save(
        FINAL_MODEL_FILE
    )

    print(
        f"\nFinal Transformer model saved to:\n"
        f"{FINAL_MODEL_FILE}"
    )


# ============================================================
# MODEL INFORMATION
# ============================================================

def display_model_information(
    model
):

    trainable_params = np.sum(
        [
            np.prod(
                variable.shape
            )
            for variable
            in model.trainable_variables
        ]
    )

    non_trainable_params = np.sum(
        [
            np.prod(
                variable.shape
            )
            for variable
            in model.non_trainable_variables
        ]
    )

    total_params = (
        trainable_params
        + non_trainable_params
    )

    print("\n" + "=" * 70)
    print("TRANSFORMER MODEL INFORMATION")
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
    print(
        "ELECTRICITY DEMAND FORECASTING - "
        "TRANSFORMER"
    )
    print("=" * 70)

    # --------------------------------------------------------
    # TensorFlow information
    # --------------------------------------------------------

    print(
        "\nTensorFlow version:"
    )

    print(
        tf.__version__
    )

    print(
        "\nAvailable GPUs:"
    )

    gpus = (
        tf.config.list_physical_devices(
            "GPU"
        )
    )

    if gpus:

        for gpu in gpus:
            print(gpu)

    else:

        print(
            "No GPU detected. "
            "Training will use CPU."
        )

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
    # Validate dimensions
    # --------------------------------------------------------

    if X_train.shape[1] != LOOKBACK_HOURS:

        raise ValueError(
            f"Expected lookback of "
            f"{LOOKBACK_HOURS}, "
            f"but received "
            f"{X_train.shape[1]}"
        )

    if y_train.shape[1] != FORECAST_HORIZON:

        raise ValueError(
            f"Expected forecast horizon "
            f"of {FORECAST_HORIZON}, "
            f"but received "
            f"{y_train.shape[1]}"
        )

    if (
        X_validation.shape[1]
        != LOOKBACK_HOURS
    ):

        raise ValueError(
            f"Expected validation "
            f"lookback of "
            f"{LOOKBACK_HOURS}, "
            f"but received "
            f"{X_validation.shape[1]}"
        )

    if (
        y_validation.shape[1]
        != FORECAST_HORIZON
    ):

        raise ValueError(
            f"Expected validation "
            f"forecast horizon of "
            f"{FORECAST_HORIZON}, "
            f"but received "
            f"{y_validation.shape[1]}"
        )

    # --------------------------------------------------------
    # Number of features
    # --------------------------------------------------------

    n_features = (
        X_train.shape[2]
    )

    print(
        "\nDataset configuration:"
    )

    print(
        f"Lookback hours : "
        f"{LOOKBACK_HOURS}"
    )

    print(
        f"Features       : "
        f"{n_features}"
    )

    print(
        f"Forecast hours : "
        f"{FORECAST_HORIZON}"
    )

    # --------------------------------------------------------
    # Build Transformer
    # --------------------------------------------------------

    model = build_model(
        input_shape=(
            LOOKBACK_HOURS,
            n_features
        )
    )

    # --------------------------------------------------------
    # Display parameters
    # --------------------------------------------------------

    display_model_information(
        model
    )

    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    (
        history,
        training_time
    ) = train_model(
        model,
        X_train,
        y_train,
        X_validation,
        y_validation
    )

    # --------------------------------------------------------
    # Results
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
    print(
        "TRANSFORMER TRAINING PIPELINE "
        "COMPLETED"
    )
    print("=" * 70)

    print(
        "\nGenerated files:"
    )

    print(
        f"\n1. Best model:"
        f"\n   {BEST_MODEL_FILE}"
    )

    print(
        f"\n2. Final model:"
        f"\n   {FINAL_MODEL_FILE}"
    )

    print(
        f"\n3. Training history:"
        f"\n   {HISTORY_FILE}"
    )

    print(
        f"\nTraining time: "
        f"{training_time / 60:.2f} minutes"
    )

    print(
        "\nNext step:"
    )

    print(
        "Evaluate the best Transformer model "
        "on the SAME test set used by "
        "the LSTM and GRU."
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":
    main()