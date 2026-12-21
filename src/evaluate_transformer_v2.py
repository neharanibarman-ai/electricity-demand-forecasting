import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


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
print("TRANSFORMER V2 TEST EVALUATION")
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

y_test = np.load(
    os.path.join(
        SEQUENCE_DIR,
        "y_test.npy"
    )
)

print(
    f"\nX_test: {X_test.shape}"
)

print(
    f"y_test: {y_test.shape}"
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

model.summary()


# ============================================================
# PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("GENERATING TEST PREDICTIONS")
print("=" * 70)

y_pred = model.predict(
    X_test,
    batch_size=64,
    verbose=1
)


print(
    f"\nPrediction shape: {y_pred.shape}"
)


# ============================================================
# FLATTEN
# ============================================================

actual_flat = y_test.flatten()
pred_flat = y_pred.flatten()


# ============================================================
# METRICS
# ============================================================

mae = mean_absolute_error(
    actual_flat,
    pred_flat
)

rmse = np.sqrt(
    mean_squared_error(
        actual_flat,
        pred_flat
    )
)

# Avoid division by zero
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

r2 = r2_score(
    actual_flat,
    pred_flat
)

forecast_accuracy = 100 - mape


# ============================================================
# RESULTS
# ============================================================

print("\n" + "=" * 70)
print("TRANSFORMER V2 TEST RESULTS")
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
# FIRST 24-HOUR FORECAST
# ============================================================

print("\n" + "=" * 70)
print("FIRST 24-HOUR FORECAST")
print("=" * 70)

print(
    "\nHour    Actual         Predicted"
)

print(
    "-" * 40
)

for i in range(24):

    print(
        f"{i+1:<8}"
        f"{y_test[0, i]:<15.2f}"
        f"{y_pred[0, i]:.2f}"
    )


# ============================================================
# HORIZON-WISE MAE
# ============================================================

print("\n" + "=" * 70)
print("HORIZON-WISE MAE")
print("=" * 70)

horizon_mae = np.mean(
    np.abs(
        y_test - y_pred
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
        f"{i+1:02d}       {value:.4f}"
    )


# ============================================================
# PREDICTION DISTRIBUTION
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


print("\n" + "=" * 70)
print("PREDICTION DISTRIBUTION")
print("=" * 70)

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
# SAVE RESULTS
# ============================================================

metrics_path = os.path.join(
    OUTPUT_DIR,
    "transformer_v2_test_metrics.txt"
)

with open(
    metrics_path,
    "w"
) as f:

    f.write(
        "TRANSFORMER V2 TEST RESULTS\n"
    )

    f.write(
        "=" * 70 + "\n\n"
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


# ============================================================
# SAVE PREDICTIONS
# ============================================================

predictions_path = os.path.join(
    OUTPUT_DIR,
    "transformer_v2_test_predictions.npz"
)

np.savez(
    predictions_path,
    y_true=y_test,
    y_pred=y_pred
)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("TRANSFORMER V2 EVALUATION COMPLETED")
print("=" * 70)

print(
    f"\nSaved metrics:\n{metrics_path}"
)

print(
    f"\nSaved predictions:\n{predictions_path}"
)

print("\n" + "=" * 70)