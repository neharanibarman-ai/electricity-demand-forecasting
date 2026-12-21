import os
import numpy as np
import tensorflow as tf
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

SEQUENCE_DIR = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "processed",
    "sequences"
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "models",
    "best_transformer.keras"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "evaluation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# POSITIONAL EMBEDDING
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

        self.projection = tf.keras.layers.Dense(
            d_model
        )

    def build(self, input_shape):

        # Build projection layer
        self.projection.build(input_shape)

        # Trainable positional embedding
        self.position_embedding = self.add_weight(
            name="position_embedding",
            shape=(
                self.sequence_length,
                self.d_model
            ),
            initializer="random_normal",
            trainable=True
        )

        super().build(input_shape)

    def call(self, inputs):

        x = self.projection(inputs)

        positions = self.position_embedding[
            tf.newaxis,
            :,
            :
        ]

        return x + positions

    def get_config(self):

        config = super().get_config()

        config.update({
            "sequence_length": self.sequence_length,
            "d_model": self.d_model
        })

        return config


# ============================================================
# TRANSFORMER ENCODER
# ============================================================

class TransformerEncoder(tf.keras.layers.Layer):

    def __init__(
        self,
        d_model,
        num_heads,
        ff_dim,
        dropout_rate=0.2,
        **kwargs
    ):
        super().__init__(**kwargs)

        self.d_model = d_model
        self.num_heads = num_heads
        self.ff_dim = ff_dim
        self.dropout_rate = dropout_rate

        # Multi-head self attention
        self.attention = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads
        )

        # Feed-forward network
        self.ffn = tf.keras.Sequential([
            tf.keras.layers.Dense(
                ff_dim,
                activation="relu"
            ),

            tf.keras.layers.Dropout(
                dropout_rate
            ),

            tf.keras.layers.Dense(
                d_model
            )
        ])

        # Layer normalization
        self.layernorm1 = tf.keras.layers.LayerNormalization(
            epsilon=1e-6
        )

        self.layernorm2 = tf.keras.layers.LayerNormalization(
            epsilon=1e-6
        )

        # Dropout
        self.dropout1 = tf.keras.layers.Dropout(
            dropout_rate
        )

        self.dropout2 = tf.keras.layers.Dropout(
            dropout_rate
        )

    def call(
        self,
        inputs,
        training=None
    ):

        # ----------------------------------------------------
        # SELF ATTENTION
        # ----------------------------------------------------

        x_norm = self.layernorm1(
            inputs
        )

        attention_output = self.attention(
            query=x_norm,
            value=x_norm,
            key=x_norm,
            training=training
        )

        attention_output = self.dropout1(
            attention_output,
            training=training
        )

        # Residual connection
        x = inputs + attention_output

        # ----------------------------------------------------
        # FEED FORWARD NETWORK
        # ----------------------------------------------------

        x_norm = self.layernorm2(
            x
        )

        ffn_output = self.ffn(
            x_norm,
            training=training
        )

        ffn_output = self.dropout2(
            ffn_output,
            training=training
        )

        # Residual connection
        return x + ffn_output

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
# BUILD TRANSFORMER
# ============================================================

def build_transformer():

    INPUT_LENGTH = 168
    NUM_FEATURES = 47
    FORECAST_HORIZON = 24

    D_MODEL = 64
    NUM_HEADS = 4
    FF_DIM = 128
    DROPOUT_RATE = 0.2

    # --------------------------------------------------------
    # INPUT
    # --------------------------------------------------------

    inputs = tf.keras.Input(
        shape=(
            INPUT_LENGTH,
            NUM_FEATURES
        ),
        name="input_sequence"
    )

    # --------------------------------------------------------
    # POSITIONAL EMBEDDING
    # --------------------------------------------------------

    x = PositionalEmbedding(
        sequence_length=INPUT_LENGTH,
        d_model=D_MODEL,
        name="positional_embedding"
    )(inputs)

    # --------------------------------------------------------
    # TRANSFORMER BLOCK 1
    # --------------------------------------------------------

    x = TransformerEncoder(
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        ff_dim=FF_DIM,
        dropout_rate=DROPOUT_RATE,
        name="transformer_encoder_1"
    )(x)

    # --------------------------------------------------------
    # TRANSFORMER BLOCK 2
    # --------------------------------------------------------

    x = TransformerEncoder(
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        ff_dim=FF_DIM,
        dropout_rate=DROPOUT_RATE,
        name="transformer_encoder_2"
    )(x)

    # --------------------------------------------------------
    # FINAL NORMALIZATION
    # --------------------------------------------------------

    x = tf.keras.layers.LayerNormalization(
        epsilon=1e-6,
        name="final_layer_norm"
    )(x)

    # --------------------------------------------------------
    # GLOBAL POOLING
    # --------------------------------------------------------

    x = tf.keras.layers.GlobalAveragePooling1D(
        name="global_average_pooling"
    )(x)

    # --------------------------------------------------------
    # DENSE HEAD
    # --------------------------------------------------------

    x = tf.keras.layers.Dense(
        128,
        activation="relu",
        name="dense_128"
    )(x)

    x = tf.keras.layers.Dropout(
        DROPOUT_RATE,
        name="output_dropout"
    )(x)

    x = tf.keras.layers.Dense(
        64,
        activation="relu",
        name="dense_64"
    )(x)

    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    outputs = tf.keras.layers.Dense(
        FORECAST_HORIZON,
        name="forecast_output"
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="ElectricityDemandTransformer"
    )

    return model


# ============================================================
# MAIN
# ============================================================

print("=" * 70)
print("ELECTRICITY DEMAND FORECASTING - TRANSFORMER EVALUATION")
print("=" * 70)

print("\nTensorFlow version:")
print(tf.__version__)


# ============================================================
# LOAD TEST DATA
# ============================================================

print("\n" + "=" * 70)
print("LOADING TEST DATA")
print("=" * 70)

X_test = np.load(
    os.path.join(
        SEQUENCE_DIR,
        "X_test.npy"
    )
)

y_test = np.load(
    os.path.join(
        SEQUENCE_DIR,
        "y_test.npy"
    )
)

print("\nX_test:")
print(X_test.shape)

print("\ny_test:")
print(y_test.shape)


# ============================================================
# LOAD TARGET SCALER
# ============================================================

target_scaler = joblib.load(
    os.path.join(
        SEQUENCE_DIR,
        "target_scaler.pkl"
    )
)

print("\nTarget scaler loaded.")


# ============================================================
# BUILD MODEL
# ============================================================

print("\n" + "=" * 70)
print("BUILDING TRANSFORMER ARCHITECTURE")
print("=" * 70)

model = build_transformer()

model.summary()


# ============================================================
# LOAD SAVED MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING SAVED TRANSFORMER MODEL")
print("=" * 70)

print("\nModel:")
print(MODEL_PATH)

custom_objects = {
    "PositionalEmbedding": PositionalEmbedding,
    "TransformerEncoder": TransformerEncoder
}

saved_model = tf.keras.models.load_model(
    MODEL_PATH,
    custom_objects=custom_objects,
    compile=False
)

print("\nSaved Transformer loaded successfully.")


# ============================================================
# VERIFY WEIGHT COUNT
# ============================================================

print("\n" + "=" * 70)
print("VERIFYING MODEL WEIGHTS")
print("=" * 70)

print(
    "\nEvaluation model weight count:",
    len(model.weights)
)

print(
    "Saved model weight count:",
    len(saved_model.weights)
)


# ============================================================
# TRANSFER WEIGHTS
# ============================================================

print("\nTransferring weights...")

model.set_weights(
    saved_model.get_weights()
)

print("Weights transferred successfully.")


# ============================================================
# PREDICTION
# ============================================================

print("\n" + "=" * 70)
print("GENERATING TEST PREDICTIONS")
print("=" * 70)

y_pred_scaled = model.predict(
    X_test,
    batch_size=64,
    verbose=1
)

print(
    "\nPrediction shape:"
)

print(
    y_pred_scaled.shape
)


# ============================================================
# INVERSE TRANSFORM
# ============================================================

y_true = target_scaler.inverse_transform(
    y_test.reshape(-1, 1)
).reshape(
    y_test.shape
)

y_pred = target_scaler.inverse_transform(
    y_pred_scaled.reshape(-1, 1)
).reshape(
    y_pred_scaled.shape
)


# ============================================================
# METRICS
# ============================================================

mae = mean_absolute_error(
    y_true.flatten(),
    y_pred.flatten()
)

rmse = np.sqrt(
    mean_squared_error(
        y_true.flatten(),
        y_pred.flatten()
    )
)

mask = y_true.flatten() != 0

mape = np.mean(
    np.abs(
        (
            y_true.flatten()[mask]
            -
            y_pred.flatten()[mask]
        )
        /
        y_true.flatten()[mask]
    )
) * 100

r2 = r2_score(
    y_true.flatten(),
    y_pred.flatten()
)

forecast_accuracy = 100 - mape


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("TRANSFORMER TEST RESULTS")
print("=" * 70)

print(
    f"\nMAE  : {mae:.4f}"
)

print(
    f"RMSE : {rmse:.4f}"
)

print(
    f"MAPE : {mape:.4f}%"
)

print(
    f"R²   : {r2:.4f}"
)

print(
    f"Forecast Accuracy (100 - MAPE): "
    f"{forecast_accuracy:.4f}%"
)


# ============================================================
# SAVE METRICS
# ============================================================

metrics_path = os.path.join(
    OUTPUT_DIR,
    "transformer_test_metrics.txt"
)

with open(
    metrics_path,
    "w"
) as f:

    f.write(
        "TRANSFORMER TEST EVALUATION\n"
    )

    f.write(
        "=" * 60 + "\n\n"
    )

    f.write(
        f"MAE  : {mae:.4f}\n"
    )

    f.write(
        f"RMSE : {rmse:.4f}\n"
    )

    f.write(
        f"MAPE : {mape:.4f}%\n"
    )

    f.write(
        f"R²   : {r2:.4f}\n"
    )

    f.write(
        f"Forecast Accuracy (100 - MAPE): "
        f"{forecast_accuracy:.4f}%\n"
    )


# ============================================================
# SAVE PREDICTIONS
# ============================================================

prediction_path = os.path.join(
    OUTPUT_DIR,
    "transformer_test_predictions.npz"
)

np.savez(
    prediction_path,
    y_true=y_true,
    y_pred=y_pred
)


# ============================================================
# FIRST 24 HOURS
# ============================================================

print("\n" + "=" * 70)
print("FIRST 24-HOUR FORECAST")
print("=" * 70)

print(
    f"\n{'Hour':<8}"
    f"{'Actual':<15}"
    f"{'Predicted':<15}"
)

print("-" * 38)

for hour in range(24):

    print(
        f"{hour + 1:<8}"
        f"{y_true[0, hour]:<15.2f}"
        f"{y_pred[0, hour]:<15.2f}"
    )


# ============================================================
# DONE
# ============================================================

print("\n" + "=" * 70)
print("TRANSFORMER EVALUATION COMPLETED")
print("=" * 70)

print("\nMetrics saved to:")
print(metrics_path)

print("\nPredictions saved to:")
print(prediction_path)

print("\n" + "=" * 70)