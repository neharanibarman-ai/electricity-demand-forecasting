import os
import numpy as np
import tensorflow as tf
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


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

MODEL_PATH = os.path.join(
    BASE_DIR,
    "outputs",
    "models",
    "best_transformer_v2.keras"
)

TARGET_SCALER_PATH = os.path.join(
    SEQUENCE_DIR,
    "target_scaler.pkl"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs",
    "evaluation"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# OUTPUT FILES
# ============================================================

METRICS_PATH = os.path.join(
    OUTPUT_DIR,
    "transformer_v2_original_scale_metrics.txt"
)

PREDICTIONS_PATH = os.path.join(
    OUTPUT_DIR,
    "transformer_v2_original_scale_predictions.npz"
)


# ============================================================
# CUSTOM LAYERS
# ============================================================

class PositionalEmbedding(tf.keras.layers.Layer):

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

        self.projection = tf.keras.layers.Dense(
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


class TransformerEncoder(tf.keras.layers.Layer):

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

        self.attention = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=d_model // num_heads,
            dropout=dropout
        )

        self.feed_forward = tf.keras.Sequential([
            tf.keras.layers.Dense(
                ff_dim,
                activation="relu"
            ),

            tf.keras.layers.Dropout(
                dropout
            ),

            tf.keras.layers.Dense(
                d_model
            )
        ])

        self.layer_norm_1 = tf.keras.layers.LayerNormalization(
            epsilon=1e-6
        )

        self.layer_norm_2 = tf.keras.layers.LayerNormalization(
            epsilon=1e-6
        )

        self.dropout_1 = tf.keras.layers.Dropout(
            dropout
        )

        self.dropout_2 = tf.keras.layers.Dropout(
            dropout
        )

    def call(
        self,
        inputs,
        training=False
    ):

        # ----------------------------------------------------
        # Self-attention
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
        # Feed-forward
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
# HEADER
# ============================================================

print("=" * 70)
print("ELECTRICITY DEMAND FORECASTING")
print("TRANSFORMER V2 ORIGINAL-SCALE EVALUATION")
print("=" * 70)

print(
    f"\nTensorFlow: {tf.__version__}"
)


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

y_test_scaled = np.load(
    os.path.join(
        SEQUENCE_DIR,
        "y_test.npy"
    )
)

print(
    f"\nX_test: {X_test.shape}"
)

print(
    f"y_test scaled: {y_test_scaled.shape}"
)


# ============================================================
# LOAD TARGET SCALER
# ============================================================

print("\n" + "=" * 70)
print("LOADING TARGET SCALER")
print("=" * 70)

target_scaler = joblib.load(
    TARGET_SCALER_PATH
)

print(
    f"\nLoaded:\n{TARGET_SCALER_PATH}"
)

print(
    f"Scaler type: "
    f"{type(target_scaler).__name__}"
)


# ============================================================
# LOAD MODEL
# ============================================================

print("\n" + "=" * 70)
print("LOADING TRANSFORMER V2")
print("=" * 70)

model = tf.keras.models.load_model(
    MODEL_PATH,

    custom_objects={
        "PositionalEmbedding": PositionalEmbedding,
        "TransformerEncoder": TransformerEncoder
    },

    compile=False
)

print(
    f"\nLoaded:\n{MODEL_PATH}"
)


# ============================================================
# MODEL SUMMARY
# ============================================================

model.summary()


# ============================================================
# GENERATE SCALED PREDICTIONS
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
    f"\nScaled prediction shape: "
    f"{y_pred_scaled.shape}"
)


# ============================================================
# INVERSE TRANSFORM
# ============================================================

print("\n" + "=" * 70)
print("CONVERTING BACK TO ORIGINAL LOAD SCALE")
print("=" * 70)


# ------------------------------------------------------------
# IMPORTANT:
#
# StandardScaler / MinMaxScaler expects:
#
#     (samples, features)
#
# Our targets are:
#
#     (samples, 24)
#
# Therefore this transformation can be performed directly.
# ------------------------------------------------------------

y_test_original = target_scaler.inverse_transform(
    y_test_scaled
)

y_pred_original = target_scaler.inverse_transform(
    y_pred_scaled
)


print(
    f"\nOriginal actual shape: "
    f"{y_test_original.shape}"
)

print(
    f"Original prediction shape: "
    f"{y_pred_original.shape}"
)


# ============================================================
# VERIFY SCALE
# ============================================================

print("\n" + "=" * 70)
print("SCALE VERIFICATION")
print("=" * 70)

print(
    f"\nActual scaled range:"
    f" {y_test_scaled.min():.4f} "
    f"to {y_test_scaled.max():.4f}"
)

print(
    f"Actual original range:"
    f" {y_test_original.min():.4f} "
    f"to {y_test_original.max():.4f}"
)

print(
    f"\nPrediction scaled range:"
    f" {y_pred_scaled.min():.4f} "
    f"to {y_pred_scaled.max():.4f}"
)

print(
    f"Prediction original range:"
    f" {y_pred_original.min():.4f} "
    f"to {y_pred_original.max():.4f}"
)


# ============================================================
# FLATTEN
# ============================================================

actual_flat = y_test_original.flatten()
pred_flat = y_pred_original.flatten()


# ============================================================
# MAE
# ============================================================

mae = mean_absolute_error(
    actual_flat,
    pred_flat
)


# ============================================================
# RMSE
# ============================================================

rmse = np.sqrt(
    mean_squared_error(
        actual_flat,
        pred_flat
    )
)


# ============================================================
# MAPE
# ============================================================

non_zero = actual_flat != 0

mape = np.mean(
    np.abs(
        (
            actual_flat[non_zero]
            -
            pred_flat[non_zero]
        )
        /
        actual_flat[non_zero]
    )
) * 100


# ============================================================
# R²
# ============================================================

r2 = r2_score(
    actual_flat,
    pred_flat
)


# ============================================================
# FORECAST ACCURACY
# ============================================================

forecast_accuracy = 100 - mape


# ============================================================
# DISTRIBUTION
# ============================================================

actual_mean = np.mean(
    actual_flat
)

actual_std = np.std(
    actual_flat
)

pred_mean = np.mean(
    pred_flat
)

pred_std = np.std(
    pred_flat
)

correlation = np.corrcoef(
    actual_flat,
    pred_flat
)[0, 1]


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("TRANSFORMER V2 ORIGINAL-SCALE TEST RESULTS")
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

print(
    f"\nActual mean : {actual_mean:.4f}"
)

print(
    f"Actual STD  : {actual_std:.4f}"
)

print(
    f"Pred mean   : {pred_mean:.4f}"
)

print(
    f"Pred STD    : {pred_std:.4f}"
)

print(
    f"Correlation : {correlation:.4f}"
)


# ============================================================
# FIRST 24-HOUR FORECAST
# ============================================================

print("\n" + "=" * 70)
print("FIRST 24-HOUR FORECAST — ORIGINAL SCALE")
print("=" * 70)

print(
    "\nHour    Actual         Predicted        Error"
)

print(
    "-" * 55
)

for i in range(24):

    actual = y_test_original[0, i]

    predicted = y_pred_original[0, i]

    error = predicted - actual

    print(
        f"{i+1:02d}      "
        f"{actual:9.2f}     "
        f"{predicted:9.2f}     "
        f"{error:9.2f}"
    )


# ============================================================
# HORIZON-WISE MAE
# ============================================================

print("\n" + "=" * 70)
print("HORIZON-WISE MAE — ORIGINAL SCALE")
print("=" * 70)

horizon_mae = np.mean(
    np.abs(
        y_test_original
        -
        y_pred_original
    ),
    axis=0
)

print(
    "\nHour     MAE"
)

print(
    "-" * 25
)

for i, value in enumerate(
    horizon_mae
):

    print(
        f"{i+1:02d}       "
        f"{value:.4f}"
    )


# ============================================================
# HORIZON-WISE RMSE
# ============================================================

horizon_rmse = np.sqrt(
    np.mean(
        (
            y_test_original
            -
            y_pred_original
        ) ** 2,
        axis=0
    )
)

print("\n" + "=" * 70)
print("HORIZON-WISE RMSE — ORIGINAL SCALE")
print("=" * 70)

print(
    "\nHour     RMSE"
)

print(
    "-" * 25
)

for i, value in enumerate(
    horizon_rmse
):

    print(
        f"{i+1:02d}       "
        f"{value:.4f}"
    )


# ============================================================
# SAVE METRICS
# ============================================================

with open(
    METRICS_PATH,
    "w"
) as f:

    f.write(
        "TRANSFORMER V2 ORIGINAL-SCALE TEST RESULTS\n"
    )

    f.write(
        "=" * 70 + "\n\n"
    )

    f.write(
        "MODEL\n"
    )

    f.write(
        f"{MODEL_PATH}\n\n"
    )

    f.write(
        "METRICS\n"
    )

    f.write(
        f"MAE: {mae:.6f}\n"
    )

    f.write(
        f"RMSE: {rmse:.6f}\n"
    )

    f.write(
        f"MAPE: {mape:.6f}%\n"
    )

    f.write(
        f"R2: {r2:.6f}\n"
    )

    f.write(
        f"Forecast Accuracy: "
        f"{forecast_accuracy:.6f}%\n"
    )

    f.write(
        f"\nActual Mean: "
        f"{actual_mean:.6f}\n"
    )

    f.write(
        f"Actual STD: "
        f"{actual_std:.6f}\n"
    )

    f.write(
        f"Prediction Mean: "
        f"{pred_mean:.6f}\n"
    )

    f.write(
        f"Prediction STD: "
        f"{pred_std:.6f}\n"
    )

    f.write(
        f"Correlation: "
        f"{correlation:.6f}\n"
    )

    f.write(
        "\nHORIZON-WISE MAE\n"
    )

    f.write(
        "-" * 30 + "\n"
    )

    for i, value in enumerate(
        horizon_mae
    ):

        f.write(
            f"Hour {i+1:02d}: "
            f"{value:.6f}\n"
        )

    f.write(
        "\nHORIZON-WISE RMSE\n"
    )

    f.write(
        "-" * 30 + "\n"
    )

    for i, value in enumerate(
        horizon_rmse
    ):

        f.write(
            f"Hour {i+1:02d}: "
            f"{value:.6f}\n"
        )


# ============================================================
# SAVE PREDICTIONS
# ============================================================

np.savez(
    PREDICTIONS_PATH,

    y_true=y_test_original,

    y_pred=y_pred_original,

    y_true_scaled=y_test_scaled,

    y_pred_scaled=y_pred_scaled
)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("ORIGINAL-SCALE EVALUATION COMPLETED")
print("=" * 70)

print(
    f"\nSaved metrics:"
    f"\n{METRICS_PATH}"
)

print(
    f"\nSaved predictions:"
    f"\n{PREDICTIONS_PATH}"
)

print("\n" + "=" * 70)