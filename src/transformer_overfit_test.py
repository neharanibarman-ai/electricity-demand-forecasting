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

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "evaluation",
    "transformer_overfit_test"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

N_SAMPLES = 500
EPOCHS = 30
BATCH_SIZE = 32

INPUT_LENGTH = 168
N_FEATURES = 47
FORECAST_HORIZON = 24

D_MODEL = 64
NUM_HEADS = 4
FF_DIM = 128
DROPOUT = 0.1


# ============================================================
# REPRODUCIBILITY
# ============================================================

np.random.seed(42)
tf.random.set_seed(42)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("TRANSFORMER 500-SAMPLE OVERFITTING TEST")
print("=" * 70)

print(f"\nTensorFlow: {tf.__version__}")
print(f"Samples   : {N_SAMPLES}")
print(f"Epochs    : {EPOCHS}")
print(f"Batch size: {BATCH_SIZE}")


# ============================================================
# LOAD TRAINING DATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING TRAINING DATA")
print("=" * 70)

X_train_path = os.path.join(
    SEQUENCE_DIR,
    "X_train.npy"
)

y_train_path = os.path.join(
    SEQUENCE_DIR,
    "y_train.npy"
)

X_train = np.load(X_train_path)
y_train = np.load(y_train_path)

print(f"\nFull X_train: {X_train.shape}")
print(f"Full y_train: {y_train.shape}")


# ============================================================
# SELECT FIRST 500 SAMPLES
# ============================================================

X_small = X_train[:N_SAMPLES]
y_small = y_train[:N_SAMPLES]

print(f"\nOverfit X: {X_small.shape}")
print(f"Overfit y: {y_small.shape}")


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
            shape=(sequence_length, output_dim),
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

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=dropout
        )

        self.feed_forward = tf.keras.Sequential([
            layers.Dense(
                ff_dim,
                activation="relu"
            ),
            layers.Dropout(dropout),
            layers.Dense(d_model)
        ])

        self.layer_norm_1 = layers.LayerNormalization(
            epsilon=1e-6
        )

        self.layer_norm_2 = layers.LayerNormalization(
            epsilon=1e-6
        )

        self.dropout_1 = layers.Dropout(dropout)
        self.dropout_2 = layers.Dropout(dropout)

    def call(
        self,
        inputs,
        training=False
    ):

        # Pre-normalization
        x_norm = self.layer_norm_1(inputs)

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

        # Feed-forward
        x_norm = self.layer_norm_2(x)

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
# BUILD TRANSFORMER
# ============================================================

print("\n" + "=" * 70)
print("BUILDING TRANSFORMER")
print("=" * 70)

inputs = layers.Input(
    shape=(INPUT_LENGTH, N_FEATURES),
    name="input_sequence"
)

x = PositionalEmbedding(
    sequence_length=INPUT_LENGTH,
    input_dim=N_FEATURES,
    output_dim=D_MODEL,
    name="positional_embedding"
)(inputs)

x = TransformerEncoder(
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    ff_dim=FF_DIM,
    dropout=DROPOUT,
    name="transformer_encoder"
)(x)

x = TransformerEncoder(
    d_model=D_MODEL,
    num_heads=NUM_HEADS,
    ff_dim=FF_DIM,
    dropout=DROPOUT,
    name="transformer_encoder_1"
)(x)

x = layers.LayerNormalization(
    epsilon=1e-6,
    name="layer_normalization"
)(x)


# ============================================================
# IMPORTANT:
# Use the LAST temporal representation instead of
# GlobalAveragePooling1D.
# ============================================================

x = x[:, -1, :]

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

model = Model(
    inputs,
    outputs,
    name="ElectricityDemandTransformerOverfit"
)


# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mae",
    metrics=[
        tf.keras.metrics.MeanAbsoluteError(
            name="mae"
        )
    ]
)


model.summary()


# ============================================================
# TRAIN
# ============================================================

print("\n" + "=" * 70)
print("STARTING 500-SAMPLE OVERFITTING TEST")
print("=" * 70)

start_time = time.time()

history = model.fit(
    X_small,
    y_small,

    validation_data=(
        X_small,
        y_small
    ),

    epochs=EPOCHS,
    batch_size=BATCH_SIZE,

    shuffle=True,

    verbose=1
)

training_time = time.time() - start_time


# ============================================================
# FINAL RESULTS
# ============================================================

train_loss = history.history["loss"]
val_loss = history.history["val_loss"]

best_epoch = int(
    np.argmin(val_loss)
) + 1

best_loss = float(
    np.min(val_loss)
)

final_loss = float(
    train_loss[-1]
)

print("\n" + "=" * 70)
print("OVERFITTING TEST RESULTS")
print("=" * 70)

print(f"\nTraining time : {training_time / 60:.2f} minutes")
print(f"Best epoch    : {best_epoch}")
print(f"Best MAE      : {best_loss:.6f}")
print(f"Final MAE     : {final_loss:.6f}")

print("\nFirst epoch MAE:")
print(f"{train_loss[0]:.6f}")

print("\nLast epoch MAE:")
print(f"{train_loss[-1]:.6f}")


# ============================================================
# PREDICTIONS ON THE SAME 500 SAMPLES
# ============================================================

print("\n" + "=" * 70)
print("CHECKING TRAINING-SAMPLE PREDICTIONS")
print("=" * 70)

predictions = model.predict(
    X_small,
    batch_size=BATCH_SIZE,
    verbose=1
)

sample_mae = np.mean(
    np.abs(y_small - predictions)
)

print(
    f"\nMAE on the same 500 training samples: "
    f"{sample_mae:.6f}"
)


# ============================================================
# PREDICTION VARIATION
# ============================================================

actual_std = np.std(y_small)
prediction_std = np.std(predictions)

print(
    f"\nActual STD     : {actual_std:.6f}"
)

print(
    f"Prediction STD : {prediction_std:.6f}"
)


# ============================================================
# SAVE MODEL
# ============================================================

model_path = os.path.join(
    OUTPUT_DIR,
    "transformer_overfit_test.keras"
)

model.save(model_path)


# ============================================================
# SAVE HISTORY
# ============================================================

history_path = os.path.join(
    OUTPUT_DIR,
    "training_history.npy"
)

np.save(
    history_path,
    history.history,
    allow_pickle=True
)


# ============================================================
# SAVE RESULTS
# ============================================================

results_path = os.path.join(
    OUTPUT_DIR,
    "overfit_results.txt"
)

with open(results_path, "w") as f:

    f.write(
        "TRANSFORMER 500-SAMPLE OVERFITTING TEST\n"
    )

    f.write("=" * 70 + "\n\n")

    f.write(
        f"Samples: {N_SAMPLES}\n"
    )

    f.write(
        f"Epochs: {EPOCHS}\n"
    )

    f.write(
        f"Batch size: {BATCH_SIZE}\n\n"
    )

    f.write(
        f"Training time: "
        f"{training_time / 60:.2f} minutes\n"
    )

    f.write(
        f"Best epoch: {best_epoch}\n"
    )

    f.write(
        f"Best MAE: {best_loss:.6f}\n"
    )

    f.write(
        f"Final MAE: {final_loss:.6f}\n"
    )

    f.write(
        f"Training sample MAE: "
        f"{sample_mae:.6f}\n"
    )

    f.write(
        f"Actual STD: "
        f"{actual_std:.6f}\n"
    )

    f.write(
        f"Prediction STD: "
        f"{prediction_std:.6f}\n"
    )


# ============================================================
# FINAL INTERPRETATION
# ============================================================

print("\n" + "=" * 70)
print("INTERPRETATION")
print("=" * 70)

if sample_mae < 0.05:

    print("""
SUCCESS:
The Transformer can overfit the 500 samples.

This means the basic architecture is capable of
learning the forecasting relationship.

The previous failure is therefore more likely related
to training configuration/generalization.
""")

elif sample_mae < 0.10:

    print("""
PARTIAL SUCCESS:
The Transformer is learning the 500 samples,
but overfitting is not yet very strong.

Further architecture/training investigation is needed.
""")

else:

    print("""
WARNING:
The Transformer cannot sufficiently overfit
500 training samples.

This indicates a likely architecture,
optimization, normalization, or implementation issue.
""")


print("\nSaved:")
print(model_path)
print(history_path)
print(results_path)

print("\n" + "=" * 70)
print("OVERFITTING TEST COMPLETED")
print("=" * 70)