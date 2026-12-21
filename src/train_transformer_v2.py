import os
import time
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = r"D:\electricity-forecasting"

SEQUENCE_DIR = os.path.join(
    BASE_DIR,
    "dataset",
    "processed",
    "sequences"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "models"
)

os.makedirs(MODEL_DIR, exist_ok=True)

# Dataset
INPUT_LENGTH = 168
N_FEATURES = 47
FORECAST_HORIZON = 24

# Transformer
D_MODEL = 64
NUM_HEADS = 4
FF_DIM = 128
DROPOUT = 0.10

# Training
EPOCHS = 50
BATCH_SIZE = 64
LEARNING_RATE = 0.0005

# Reproducibility
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# OUTPUT FILES
# ============================================================

BEST_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "best_transformer_v2.keras"
)

FINAL_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "transformer_v2_final.keras"
)

HISTORY_PATH = os.path.join(
    MODEL_DIR,
    "transformer_v2_training_history.npy"
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("ELECTRICITY DEMAND FORECASTING")
print("TRANSFORMER V2 TRAINING")
print("=" * 70)

print(f"\nTensorFlow : {tf.__version__}")
print(f"Input      : ({INPUT_LENGTH}, {N_FEATURES})")
print(f"Output     : {FORECAST_HORIZON} hours")
print(f"D_MODEL    : {D_MODEL}")
print(f"Heads      : {NUM_HEADS}")
print(f"FF_DIM     : {FF_DIM}")
print(f"Dropout    : {DROPOUT}")
print(f"Batch size : {BATCH_SIZE}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"Epochs     : {EPOCHS}")


# ============================================================
# LOAD DATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING SEQUENCE DATA")
print("=" * 70)

X_train = np.load(
    os.path.join(
        SEQUENCE_DIR,
        "X_train.npy"
    )
)

y_train = np.load(
    os.path.join(
        SEQUENCE_DIR,
        "y_train.npy"
    )
)

X_val = np.load(
    os.path.join(
        SEQUENCE_DIR,
        "X_validation.npy"
    )
)

y_val = np.load(
    os.path.join(
        SEQUENCE_DIR,
        "y_validation.npy"
    )
)

print(f"\nX_train: {X_train.shape}")
print(f"y_train: {y_train.shape}")

print(f"\nX_validation: {X_val.shape}")
print(f"y_validation: {y_val.shape}")


# ============================================================
# VERIFY SHAPES
# ============================================================

assert X_train.shape[1] == INPUT_LENGTH
assert X_train.shape[2] == N_FEATURES

assert y_train.shape[1] == FORECAST_HORIZON

assert X_val.shape[1] == INPUT_LENGTH
assert X_val.shape[2] == N_FEATURES

assert y_val.shape[1] == FORECAST_HORIZON


# ============================================================
# POSITIONAL EMBEDDING
# ============================================================

class PositionalEmbedding(layers.Layer):

    def __init__(
        self,
        sequence_length,
        input_dim,
        output_dim,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.sequence_length = sequence_length
        self.input_dim = input_dim
        self.output_dim = output_dim

        self.projection = layers.Dense(
            output_dim
        )

        self.position_embedding = self.add_weight(
            name="position_embedding",
            shape=(
                sequence_length,
                output_dim
            ),
            initializer="random_normal",
            trainable=True
        )

    def call(self, inputs):

        x = self.projection(inputs)

        positions = self.position_embedding[
            :tf.shape(x)[1]
        ]

        return x + positions

    def get_config(self):

        config = super().get_config()

        config.update({
            "sequence_length": self.sequence_length,
            "input_dim": self.input_dim,
            "output_dim": self.output_dim
        })

        return config


# ============================================================
# TRANSFORMER ENCODER
# ============================================================

class TransformerEncoder(layers.Layer):

    def __init__(
        self,
        d_model,
        num_heads,
        ff_dim,
        dropout=0.1,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.d_model = d_model
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout

        # Multi-head self-attention
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=dropout
        )

        # Feed-forward network
        self.feed_forward = tf.keras.Sequential([
            layers.Dense(
                ff_dim,
                activation="relu"
            ),

            layers.Dropout(
                dropout
            ),

            layers.Dense(
                d_model
            )
        ])

        # Layer normalization
        self.layer_norm_1 = layers.LayerNormalization(
            epsilon=1e-6
        )

        self.layer_norm_2 = layers.LayerNormalization(
            epsilon=1e-6
        )

        # Residual dropout
        self.dropout_1 = layers.Dropout(
            dropout
        )

        self.dropout_2 = layers.Dropout(
            dropout
        )

    def call(
        self,
        inputs,
        training=False
    ):

        # ----------------------------------------------------
        # Self-attention block
        # ----------------------------------------------------

        x_norm = self.layer_norm_1(
            inputs
        )

        attention_output = self.attention(
            x_norm,
            x_norm,
            training=training
        )

        attention_output = self.dropout_1(
            attention_output,
            training=training
        )

        x = inputs + attention_output

        # ----------------------------------------------------
        # Feed-forward block
        # ----------------------------------------------------

        x_norm = self.layer_norm_2(
            x
        )

        ff_output = self.feed_forward(
            x_norm,
            training=training
        )

        ff_output = self.dropout_2(
            ff_output,
            training=training
        )

        return x + ff_output

    def get_config(self):

        config = super().get_config()

        config.update({
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "ff_dim": self.ff_dim,
            "dropout": self.dropout_rate
        })

        return config


# ============================================================
# BUILD MODEL
# ============================================================

print("\n" + "=" * 70)
print("BUILDING TRANSFORMER V2")
print("=" * 70)

inputs = layers.Input(
    shape=(
        INPUT_LENGTH,
        N_FEATURES
    ),
    name="input_sequence"
)


# ------------------------------------------------------------
# Feature projection + positional embedding
# ------------------------------------------------------------

x = PositionalEmbedding(
    sequence_length=INPUT_LENGTH,
    input_dim=N_FEATURES,
    output_dim=D_MODEL,
    name="positional_embedding"
)(inputs)


# ------------------------------------------------------------
# Transformer Encoder 1
# ------------------------------------------------------------

x = TransformerEncoder(
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    ff_dim=FF_DIM,
    dropout=DROPOUT,
    name="transformer_encoder"
)(x)


# ------------------------------------------------------------
# Transformer Encoder 2
# ------------------------------------------------------------

x = TransformerEncoder(
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    ff_dim=FF_DIM,
    dropout=DROPOUT,
    name="transformer_encoder_1"
)(x)


# ------------------------------------------------------------
# Final normalization
# ------------------------------------------------------------

x = layers.LayerNormalization(
    epsilon=1e-6,
    name="layer_normalization"
)(x)


# ============================================================
# IMPORTANT V2 CHANGE
# ============================================================
#
# V1:
#     GlobalAveragePooling1D()
#
# V2:
#     Take the LAST temporal representation.
#
# This preserves the representation corresponding to the
# most recent point in the 168-hour input sequence.
# ============================================================

x = x[:, -1, :]


# ------------------------------------------------------------
# Forecasting head
# ------------------------------------------------------------

x = layers.Dense(
    128,
    activation="relu",
    name="dense"
)(x)

x = layers.Dropout(
    DROPOUT,
    name="dropout"
)(x)

x = layers.Dense(
    64,
    activation="relu",
    name="dense_1"
)(x)

outputs = layers.Dense(
    FORECAST_HORIZON,
    name="dense_2"
)(x)


# ------------------------------------------------------------
# Create model
# ------------------------------------------------------------

model = Model(
    inputs=inputs,
    outputs=outputs,
    name="ElectricityDemandTransformerV2"
)


# ============================================================
# COMPILE
# ============================================================

optimizer = tf.keras.optimizers.Adam(
    learning_rate=LEARNING_RATE
)

model.compile(
    optimizer=optimizer,

    loss="mae",

    metrics=[
        tf.keras.metrics.MeanAbsoluteError(
            name="mae"
        )
    ]
)


# ============================================================
# MODEL SUMMARY
# ============================================================

model.summary()


# ============================================================
# CALLBACKS
# ============================================================

print("\n" + "=" * 70)
print("CONFIGURING CALLBACKS")
print("=" * 70)


# Save best validation model
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=BEST_MODEL_PATH,
    monitor="val_mae",
    mode="min",
    save_best_only=True,
    verbose=1
)


# Stop when validation stops improving
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_mae",
    mode="min",
    patience=8,
    restore_best_weights=True,
    verbose=1
)


# Reduce learning rate when validation plateaus
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_mae",
    mode="min",
    factor=0.5,
    patience=3,
    min_lr=1e-6,
    verbose=1
)


# Terminate if NaN appears
terminate_nan = tf.keras.callbacks.TerminateOnNaN()


callbacks = [
    checkpoint,
    early_stopping,
    reduce_lr,
    terminate_nan
]


# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 70)
print("STARTING TRANSFORMER V2 TRAINING")
print("=" * 70)

print("\nTraining on:")
print(f"  X_train: {X_train.shape}")
print(f"  y_train: {y_train.shape}")

print("\nValidation on:")
print(f"  X_validation: {X_val.shape}")
print(f"  y_validation: {y_val.shape}")

print("\nTraining may take considerable time on CPU.")
print("Do not close the terminal while training is running.\n")


start_time = time.time()

history = model.fit(
    X_train,
    y_train,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    shuffle=True,

    callbacks=callbacks,

    verbose=1
)

training_time = time.time() - start_time


# ============================================================
# SAVE FINAL MODEL
# ============================================================

print("\n" + "=" * 70)
print("SAVING FINAL MODEL")
print("=" * 70)

model.save(
    FINAL_MODEL_PATH
)

print(
    f"\nFinal model saved to:\n"
    f"{FINAL_MODEL_PATH}"
)


# ============================================================
# SAVE TRAINING HISTORY
# ============================================================

np.save(
    HISTORY_PATH,
    history.history,
    allow_pickle=True
)

print(
    f"\nTraining history saved to:\n"
    f"{HISTORY_PATH}"
)


# ============================================================
# TRAINING RESULTS
# ============================================================

train_mae = history.history["mae"]
val_mae = history.history["val_mae"]

best_epoch = int(
    np.argmin(val_mae)
) + 1

best_val_mae = float(
    np.min(val_mae)
)

final_train_mae = float(
    train_mae[-1]
)

final_val_mae = float(
    val_mae[-1]
)


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("TRANSFORMER V2 TRAINING RESULTS")
print("=" * 70)

print(
    f"\nTraining time      : "
    f"{training_time / 60:.2f} minutes"
)

print(
    f"Epochs completed   : "
    f"{len(train_mae)}"
)

print(
    f"Best epoch         : "
    f"{best_epoch}"
)

print(
    f"Best validation MAE: "
    f"{best_val_mae:.6f}"
)

print(
    f"Final training MAE : "
    f"{final_train_mae:.6f}"
)

print(
    f"Final validation MAE: "
    f"{final_val_mae:.6f}"
)


# ============================================================
# PRINT LAST 10 EPOCHS
# ============================================================

print("\n" + "=" * 70)
print("LAST TRAINING EPOCHS")
print("=" * 70)

start_index = max(
    0,
    len(train_mae) - 10
)

print(
    "\nEpoch       Train MAE       Validation MAE"
)

print("-" * 50)

for i in range(
    start_index,
    len(train_mae)
):

    print(
        f"{i + 1:5d}       "
        f"{train_mae[i]:.6f}       "
        f"{val_mae[i]:.6f}"
    )


# ============================================================
# SAVE TEXT REPORT
# ============================================================

REPORT_PATH = os.path.join(
    MODEL_DIR,
    "transformer_v2_training_report.txt"
)

with open(
    REPORT_PATH,
    "w"
) as f:

    f.write(
        "ELECTRICITY DEMAND FORECASTING\n"
    )

    f.write(
        "TRANSFORMER V2 TRAINING REPORT\n"
    )

    f.write(
        "=" * 70 + "\n\n"
    )

    f.write(
        f"TensorFlow: {tf.__version__}\n"
    )

    f.write(
        f"Input shape: "
        f"({INPUT_LENGTH}, {N_FEATURES})\n"
    )

    f.write(
        f"Forecast horizon: "
        f"{FORECAST_HORIZON}\n"
    )

    f.write(
        f"D_MODEL: {D_MODEL}\n"
    )

    f.write(
        f"NUM_HEADS: {NUM_HEADS}\n"
    )

    f.write(
        f"FF_DIM: {FF_DIM}\n"
    )

    f.write(
        f"DROPOUT: {DROPOUT}\n"
    )

    f.write(
        f"Learning rate: "
        f"{LEARNING_RATE}\n"
    )

    f.write(
        f"Batch size: "
        f"{BATCH_SIZE}\n"
    )

    f.write(
        f"Configured epochs: "
        f"{EPOCHS}\n\n"
    )

    f.write(
        f"Epochs completed: "
        f"{len(train_mae)}\n"
    )

    f.write(
        f"Training time: "
        f"{training_time / 60:.2f} minutes\n"
    )

    f.write(
        f"Best epoch: "
        f"{best_epoch}\n"
    )

    f.write(
        f"Best validation MAE: "
        f"{best_val_mae:.6f}\n"
    )

    f.write(
        f"Final training MAE: "
        f"{final_train_mae:.6f}\n"
    )

    f.write(
        f"Final validation MAE: "
        f"{final_val_mae:.6f}\n"
    )


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("TRANSFORMER V2 TRAINING COMPLETED")
print("=" * 70)

print("\nFiles created:")

print(
    f"\nBest model:"
    f"\n{BEST_MODEL_PATH}"
)

print(
    f"\nFinal model:"
    f"\n{FINAL_MODEL_PATH}"
)

print(
    f"\nTraining history:"
    f"\n{HISTORY_PATH}"
)

print(
    f"\nTraining report:"
    f"\n{REPORT_PATH}"
)

print("\n" + "=" * 70)