import os
import zipfile
import tempfile

import h5py
import numpy as np
import tensorflow as tf
import joblib

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "models",
    "best_transformer.keras"
)

SEQUENCE_DIR = os.path.join(
    PROJECT_ROOT,
    "dataset",
    "processed",
    "sequences"
)

OUTPUT_DIR = os.path.join(
    PROJECT_ROOT,
    "outputs",
    "evaluation"
)

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ============================================================
# CONFIGURATION
# ============================================================

LOOKBACK = 168
NUM_FEATURES = 47
FORECAST_HORIZON = 24

D_MODEL = 64
NUM_HEADS = 4
FF_DIM = 128
DROPOUT = 0.2


# ============================================================
# POSITIONAL EMBEDDING
# ============================================================

class PositionalEmbedding(
    tf.keras.layers.Layer
):

    def __init__(
        self,
        sequence_length,
        d_model,
        **kwargs
    ):

        super().__init__(
            **kwargs
        )

        self.sequence_length = sequence_length
        self.d_model = d_model

        self.projection = tf.keras.layers.Dense(
            d_model
        )

    def build(
        self,
        input_shape
    ):

        self.projection.build(
            input_shape
        )

        self.position_embedding = self.add_weight(
            name="position_embedding",
            shape=(
                self.sequence_length,
                self.d_model
            ),
            initializer="zeros",
            trainable=True
        )

        super().build(
            input_shape
        )

    def call(
        self,
        inputs
    ):

        x = self.projection(
            inputs
        )

        positions = self.position_embedding[
            tf.newaxis,
            :,
            :
        ]

        return x + positions


# ============================================================
# TRANSFORMER ENCODER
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

        self.attention = (
            tf.keras.layers.MultiHeadAttention(
                num_heads=num_heads,
                key_dim=d_model // num_heads
            )
        )

        self.feed_forward = (
            tf.keras.Sequential(
                [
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
                ],
                name="feed_forward"
            )
        )

        self.layer_norm_1 = (
            tf.keras.layers.LayerNormalization(
                epsilon=1e-6,
                name="layer_norm_1"
            )
        )

        self.layer_norm_2 = (
            tf.keras.layers.LayerNormalization(
                epsilon=1e-6,
                name="layer_norm_2"
            )
        )

        self.dropout_1 = (
            tf.keras.layers.Dropout(
                dropout_rate,
                name="dropout_1"
            )
        )

        self.dropout_2 = (
            tf.keras.layers.Dropout(
                dropout_rate,
                name="dropout_2"
            )
        )

    def call(
        self,
        inputs,
        training=None
    ):

        # ----------------------------------------------------
        # SELF ATTENTION
        # ----------------------------------------------------

        normalized = self.layer_norm_1(
            inputs
        )

        attention_output = self.attention(
            query=normalized,
            key=normalized,
            value=normalized,
            training=training
        )

        attention_output = self.dropout_1(
            attention_output,
            training=training
        )

        x = inputs + attention_output

        # ----------------------------------------------------
        # FEED FORWARD
        # ----------------------------------------------------

        normalized = self.layer_norm_2(
            x
        )

        ff_output = self.feed_forward(
            normalized,
            training=training
        )

        ff_output = self.dropout_2(
            ff_output,
            training=training
        )

        return x + ff_output


# ============================================================
# BUILD MODEL
# ============================================================

def build_transformer():

    inputs = tf.keras.Input(
        shape=(
            LOOKBACK,
            NUM_FEATURES
        ),
        name="input_sequence"
    )

    # --------------------------------------------------------
    # POSITIONAL EMBEDDING
    # --------------------------------------------------------

    x = PositionalEmbedding(
        sequence_length=LOOKBACK,
        d_model=D_MODEL,
        name="positional_embedding"
    )(inputs)

    # --------------------------------------------------------
    # TRANSFORMER ENCODER 1
    # --------------------------------------------------------

    x = TransformerEncoder(
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        ff_dim=FF_DIM,
        dropout_rate=DROPOUT,
        name="transformer_encoder"
    )(x)

    # --------------------------------------------------------
    # TRANSFORMER ENCODER 2
    # --------------------------------------------------------

    x = TransformerEncoder(
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        ff_dim=FF_DIM,
        dropout_rate=DROPOUT,
        name="transformer_encoder_1"
    )(x)

    # --------------------------------------------------------
    # FINAL NORMALIZATION
    # --------------------------------------------------------

    x = tf.keras.layers.LayerNormalization(
        epsilon=1e-6,
        name="layer_normalization"
    )(x)

    # --------------------------------------------------------
    # GLOBAL AVERAGE POOLING
    # --------------------------------------------------------

    x = tf.keras.layers.GlobalAveragePooling1D(
        name="global_average_pooling1d"
    )(x)

    # --------------------------------------------------------
    # DENSE 128
    # --------------------------------------------------------

    x = tf.keras.layers.Dense(
        128,
        activation="relu",
        name="dense"
    )(x)

    # --------------------------------------------------------
    # DROPOUT
    # --------------------------------------------------------

    x = tf.keras.layers.Dropout(
        DROPOUT,
        name="dropout"
    )(x)

    # --------------------------------------------------------
    # DENSE 64
    # --------------------------------------------------------

    x = tf.keras.layers.Dense(
        64,
        activation="relu",
        name="dense_1"
    )(x)

    # --------------------------------------------------------
    # OUTPUT
    # --------------------------------------------------------

    outputs = tf.keras.layers.Dense(
        FORECAST_HORIZON,
        name="dense_2"
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="ElectricityDemandTransformer"
    )

    return model


# ============================================================
# EXTRACT HDF5 WEIGHTS
# ============================================================

def extract_weights():

    print("\nExtracting model.weights.h5...")

    temp_dir = tempfile.mkdtemp(
        prefix="transformer_recovery_"
    )

    with zipfile.ZipFile(
        MODEL_PATH,
        "r"
    ) as archive:

        archive.extract(
            "model.weights.h5",
            temp_dir
        )

    weights_path = os.path.join(
        temp_dir,
        "model.weights.h5"
    )

    print(
        "Extracted to:"
    )

    print(
        weights_path
    )

    return weights_path


# ============================================================
# READ DATASET
# ============================================================

def read_dataset(
    h5_file,
    path
):

    return np.array(
        h5_file[path]
    )


# ============================================================
# LOAD ALL TRAINED WEIGHTS
# ============================================================

def load_trained_weights(
    model,
    weights_path
):

    print("\n" + "=" * 70)
    print("LOADING TRAINED WEIGHTS DIRECTLY FROM HDF5")
    print("=" * 70)

    with h5py.File(
        weights_path,
        "r"
    ) as h5:

        # ----------------------------------------------------
        # POSITIONAL EMBEDDING
        # ----------------------------------------------------

        print(
            "\nLoading positional embedding..."
        )

        projection_kernel = read_dataset(
            h5,
            "layers/positional_embedding/projection/vars/0"
        )

        projection_bias = read_dataset(
            h5,
            "layers/positional_embedding/projection/vars/1"
        )

        position_embedding = read_dataset(
            h5,
            "layers/positional_embedding/vars/0"
        )

        positional_layer = model.get_layer(
            "positional_embedding"
        )

        positional_layer.projection.set_weights(
            [
                projection_kernel,
                projection_bias
            ]
        )

        positional_layer.position_embedding.assign(
            position_embedding
        )

        print(
            "  Projection:",
            projection_kernel.shape,
            projection_bias.shape
        )

        print(
            "  Position:",
            position_embedding.shape
        )

        # ----------------------------------------------------
        # TRANSFORMER ENCODER 1
        # ----------------------------------------------------

        print(
            "\nLoading Transformer encoder 1..."
        )

        encoder_1 = model.get_layer(
            "transformer_encoder"
        )

        load_encoder_weights(
            h5,
            encoder_1,
            "transformer_encoder"
        )

        # ----------------------------------------------------
        # TRANSFORMER ENCODER 2
        # ----------------------------------------------------

        print(
            "\nLoading Transformer encoder 2..."
        )

        encoder_2 = model.get_layer(
            "transformer_encoder_1"
        )

        load_encoder_weights(
            h5,
            encoder_2,
            "transformer_encoder_1"
        )

        # ----------------------------------------------------
        # FINAL NORMALIZATION
        # ----------------------------------------------------

        print(
            "\nLoading final normalization..."
        )

        final_norm = model.get_layer(
            "layer_normalization"
        )

        gamma = read_dataset(
            h5,
            "layers/layer_normalization/vars/0"
        )

        beta = read_dataset(
            h5,
            "layers/layer_normalization/vars/1"
        )

        final_norm.set_weights(
            [
                gamma,
                beta
            ]
        )

        # ----------------------------------------------------
        # DENSE 128
        # ----------------------------------------------------

        print(
            "Loading Dense 128..."
        )

        dense_128 = model.get_layer(
            "dense"
        )

        dense_128.set_weights(
            [
                read_dataset(
                    h5,
                    "layers/dense/vars/0"
                ),
                read_dataset(
                    h5,
                    "layers/dense/vars/1"
                )
            ]
        )

        # ----------------------------------------------------
        # DENSE 64
        # ----------------------------------------------------

        print(
            "Loading Dense 64..."
        )

        dense_64 = model.get_layer(
            "dense_1"
        )

        dense_64.set_weights(
            [
                read_dataset(
                    h5,
                    "layers/dense_1/vars/0"
                ),
                read_dataset(
                    h5,
                    "layers/dense_1/vars/1"
                )
            ]
        )

        # ----------------------------------------------------
        # OUTPUT
        # ----------------------------------------------------

        print(
            "Loading output layer..."
        )

        output_layer = model.get_layer(
            "dense_2"
        )

        output_layer.set_weights(
            [
                read_dataset(
                    h5,
                    "layers/dense_2/vars/0"
                ),
                read_dataset(
                    h5,
                    "layers/dense_2/vars/1"
                )
            ]
        )

    print(
        "\nAll model weights loaded."
    )


# ============================================================
# LOAD ENCODER WEIGHTS
# ============================================================

def load_encoder_weights(
    h5,
    encoder,
    prefix
):

    # --------------------------------------------------------
    # ATTENTION
    # --------------------------------------------------------

    attention = encoder.attention

    attention.query_dense.set_weights(
        [
            read_dataset(
                h5,
                f"layers/{prefix}/attention/query_dense/vars/0"
            ),
            read_dataset(
                h5,
                f"layers/{prefix}/attention/query_dense/vars/1"
            )
        ]
    )

    attention.key_dense.set_weights(
        [
            read_dataset(
                h5,
                f"layers/{prefix}/attention/key_dense/vars/0"
            ),
            read_dataset(
                h5,
                f"layers/{prefix}/attention/key_dense/vars/1"
            )
        ]
    )

    attention.value_dense.set_weights(
        [
            read_dataset(
                h5,
                f"layers/{prefix}/attention/value_dense/vars/0"
            ),
            read_dataset(
                h5,
                f"layers/{prefix}/attention/value_dense/vars/1"
            )
        ]
    )

    attention.output_dense.set_weights(
        [
            read_dataset(
                h5,
                f"layers/{prefix}/attention/output_dense/vars/0"
            ),
            read_dataset(
                h5,
                f"layers/{prefix}/attention/output_dense/vars/1"
            )
        ]
    )

    # --------------------------------------------------------
    # FEED FORWARD DENSE 1
    # --------------------------------------------------------

    ff_dense_1 = encoder.feed_forward.layers[0]

    ff_dense_1.set_weights(
        [
            read_dataset(
                h5,
                f"layers/{prefix}/feed_forward/layers/dense/vars/0"
            ),
            read_dataset(
                h5,
                f"layers/{prefix}/feed_forward/layers/dense/vars/1"
            )
        ]
    )

    # --------------------------------------------------------
    # FEED FORWARD DENSE 2
    # --------------------------------------------------------

    ff_dense_2 = encoder.feed_forward.layers[2]

    ff_dense_2.set_weights(
        [
            read_dataset(
                h5,
                f"layers/{prefix}/feed_forward/layers/dense_1/vars/0"
            ),
            read_dataset(
                h5,
                f"layers/{prefix}/feed_forward/layers/dense_1/vars/1"
            )
        ]
    )

    # --------------------------------------------------------
    # LAYER NORMALIZATION 1
    # --------------------------------------------------------

    encoder.layer_norm_1.set_weights(
        [
            read_dataset(
                h5,
                f"layers/{prefix}/layer_norm_1/vars/0"
            ),
            read_dataset(
                h5,
                f"layers/{prefix}/layer_norm_1/vars/1"
            )
        ]
    )

    # --------------------------------------------------------
    # LAYER NORMALIZATION 2
    # --------------------------------------------------------

    encoder.layer_norm_2.set_weights(
        [
            read_dataset(
                h5,
                f"layers/{prefix}/layer_norm_2/vars/0"
            ),
            read_dataset(
                h5,
                f"layers/{prefix}/layer_norm_2/vars/1"
            )
        ]
    )

    print(
        "  Attention weights loaded."
    )

    print(
        "  Feed-forward weights loaded."
    )

    print(
        "  Layer normalization weights loaded."
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate(
    model
):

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

    target_scaler = joblib.load(
        os.path.join(
            SEQUENCE_DIR,
            "target_scaler.pkl"
        )
    )

    print(
        "\nX_test:",
        X_test.shape
    )

    print(
        "y_test:",
        y_test.shape
    )

    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("GENERATING TRANSFORMER TEST PREDICTIONS")
    print("=" * 70)

    y_pred_scaled = model.predict(
        X_test,
        batch_size=64,
        verbose=1
    )

    # --------------------------------------------------------
    # INVERSE SCALING
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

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

    accuracy = 100 - mape

    # --------------------------------------------------------
    # DISPLAY
    # --------------------------------------------------------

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
        f"{accuracy:.4f}%"
    )

    # --------------------------------------------------------
    # FIRST FORECAST
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FIRST 24-HOUR FORECAST")
    print("=" * 70)

    print(
        f"\n{'Hour':<8}"
        f"{'Actual':<15}"
        f"{'Predicted':<15}"
    )

    print(
        "-" * 38
    )

    for hour in range(24):

        print(
            f"{hour + 1:<8}"
            f"{y_true[0, hour]:<15.2f}"
            f"{y_pred[0, hour]:<15.2f}"
        )

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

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
            f"{accuracy:.4f}%\n"
        )

    prediction_path = os.path.join(
        OUTPUT_DIR,
        "transformer_test_predictions.npz"
    )

    np.savez(
        prediction_path,
        y_true=y_true,
        y_pred=y_pred
    )

    print("\nSaved:")
    print(metrics_path)
    print(prediction_path)

    return {
        "mae": mae,
        "rmse": rmse,
        "mape": mape,
        "r2": r2,
        "accuracy": accuracy
    }


# ============================================================
# MAIN
# ============================================================

print("=" * 70)
print("ELECTRICITY DEMAND FORECASTING")
print("DIRECT TRANSFORMER CHECKPOINT RECOVERY")
print("=" * 70)

print(
    "\nTensorFlow:",
    tf.__version__
)

print(
    "\nCheckpoint:",
    MODEL_PATH
)


# ============================================================
# EXTRACT
# ============================================================

weights_path = extract_weights()


# ============================================================
# BUILD
# ============================================================

print("\n" + "=" * 70)
print("BUILDING TRANSFORMER")
print("=" * 70)

model = build_transformer()

model.summary()


# ============================================================
# LOAD WEIGHTS
# ============================================================

load_trained_weights(
    model,
    weights_path
)


# ============================================================
# EVALUATE
# ============================================================

results = evaluate(
    model
)


# ============================================================
# COMPLETE
# ============================================================

print("\n" + "=" * 70)
print("TRANSFORMER CHECKPOINT RECOVERY COMPLETED")
print("=" * 70)