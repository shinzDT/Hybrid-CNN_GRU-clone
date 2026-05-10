"""
model.py — Hybrid CNN-GRU Model for Android Malware Detection
==============================================================
Architecture (based on Harisankar Kalathil Salim, NCI 2024):

    Input (batch, 500)  — integer API call indices
      → Embedding(vocab_size, 64)
      → Conv1D(256, k=3) → BN → Dropout(0.3)
      → Conv1D(128, k=3) → BN → Dropout(0.3) → MaxPool(2)
      → Conv1D(64,  k=3) → BN → Dropout(0.3) → MaxPool(2)
      → Conv1D(32,  k=3) → BN → Dropout(0.3) → MaxPool(2)
      → GRU(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.3)
      → GRU(64,  dropout=0.3, recurrent_dropout=0.3)
      → Dense(128, relu) → Dropout(0.3)
      → Dense(1, sigmoid)

    Optimizer : Adam
    Loss      : binary_crossentropy
    Metric    : accuracy
"""

import tensorflow as tf
from tensorflow.keras import layers, models


def build_cnn_gru(vocab_size: int,
                  seq_length: int = 500,
                  embed_dim: int = 64) -> tf.keras.Model:
    """
    Build and return a compiled Hybrid CNN-GRU model.

    Parameters
    ----------
    vocab_size : int
        Number of unique API calls in the vocabulary dictionary.
    seq_length : int
        Maximum length of an API call sequence (default 500).
    embed_dim : int
        Dimension of the embedding vectors (default 64).

    Returns
    -------
    tf.keras.Model
        Compiled Keras model ready for training.
    """

    inp = layers.Input(shape=(seq_length,), dtype="int32", name="input")

    # ── Embedding ────────────────────────────────────────────────────
    # +1 because index 0 is reserved for padding (no API call)
    x = layers.Embedding(input_dim=vocab_size + 1,
                         output_dim=embed_dim,
                         name="embedding")(inp)
    # Shape: (batch, 500, 64)

    # ── Conv1D Block 1 (256 filters) — NO MaxPool ────────────────────
    x = layers.Conv1D(256, kernel_size=3, activation="relu",
                      padding="same", name="conv1d_1")(x)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.Dropout(0.3, name="drop_1")(x)
    # Shape: (batch, 500, 256)

    # ── Conv1D Block 2 (128 filters) + MaxPool ──────────────────────
    x = layers.Conv1D(128, kernel_size=3, activation="relu",
                      padding="same", name="conv1d_2")(x)
    x = layers.BatchNormalization(name="bn_2")(x)
    x = layers.Dropout(0.3, name="drop_2")(x)
    x = layers.MaxPooling1D(pool_size=2, name="maxpool_2")(x)
    # Shape: (batch, 250, 128)

    # ── Conv1D Block 3 (64 filters) + MaxPool ───────────────────────
    x = layers.Conv1D(64, kernel_size=3, activation="relu",
                      padding="same", name="conv1d_3")(x)
    x = layers.BatchNormalization(name="bn_3")(x)
    x = layers.Dropout(0.3, name="drop_3")(x)
    x = layers.MaxPooling1D(pool_size=2, name="maxpool_3")(x)
    # Shape: (batch, 125, 64)

    # ── Conv1D Block 4 (32 filters) + MaxPool ───────────────────────
    x = layers.Conv1D(32, kernel_size=3, activation="relu",
                      padding="same", name="conv1d_4")(x)
    x = layers.BatchNormalization(name="bn_4")(x)
    x = layers.Dropout(0.3, name="drop_4")(x)
    x = layers.MaxPooling1D(pool_size=2, name="maxpool_4")(x)
    # Shape: (batch, 62, 32)

    # ── GRU Block ───────────────────────────────────────────────────
    x = layers.GRU(128, return_sequences=True,
                   dropout=0.3, recurrent_dropout=0.3,
                   name="gru_1")(x)
    x = layers.GRU(64,
                   dropout=0.3, recurrent_dropout=0.3,
                   name="gru_2")(x)
    # Shape: (batch, 64)

    # ── Classifier Head ─────────────────────────────────────────────
    x = layers.Dense(128, activation="relu", name="dense_1")(x)
    x = layers.Dropout(0.3, name="drop_dense")(x)
    out = layers.Dense(1, activation="sigmoid", name="output")(x)

    model = models.Model(inputs=inp, outputs=out, name="Hybrid_CNN_GRU")
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ── Quick test ──────────────────────────────────────────────────────
if __name__ == "__main__":
    m = build_cnn_gru(vocab_size=20000, seq_length=500, embed_dim=64)
    m.summary()
