"""
cnn_lstm.py
-----------
CNN-LSTM feature extractor from Section 5.2 of the paper.

Each flow in a 10-step window is passed (time-distributed) through two 1D
convolutions, pooling and dropout; an LSTM then reads the pooled per-flow
representations across the window and emits a 128-dimensional embedding h_t.

A small frozen softmax head (the "supervised classifier" of Section 3.1) is
provided separately so the DQN state can include the class-probability vector
p_t. Keras / TensorFlow 2.16.
"""

from __future__ import annotations
import tensorflow as tf
from tensorflow.keras import layers, Model, Input

EMBED_DIM = 128


def build_encoder(n_features: int, window: int = 10, embed_dim: int = EMBED_DIM) -> Model:
    """Return the CNN-LSTM encoder mapping (window, n_features) -> embed_dim."""
    inp = Input(shape=(window, n_features), name="flow_window")
    x = layers.TimeDistributed(layers.Reshape((n_features, 1)))(inp)
    x = layers.TimeDistributed(
        layers.Conv1D(64, kernel_size=3, padding="same", activation="relu"))(x)
    x = layers.TimeDistributed(
        layers.Conv1D(128, kernel_size=5, padding="same", activation="relu"))(x)
    x = layers.TimeDistributed(layers.MaxPooling1D(pool_size=2))(x)
    x = layers.TimeDistributed(layers.Dropout(0.5))(x)
    x = layers.TimeDistributed(layers.Flatten())(x)
    h = layers.LSTM(embed_dim, name="embedding")(x)          # h_t in R^128
    return Model(inp, h, name="cnn_lstm_encoder")


def build_supervised_classifier(n_features: int, n_classes: int, window: int = 10) -> Model:
    """Encoder + softmax head, trained supervised to provide p_t (frozen later).

    This is the upper-bound CNN-LSTM baseline of Section 6.3 and also the source
    of the class-probability context signal p_t in Eq. (2).
    """
    enc = build_encoder(n_features, window)
    logits = layers.Dense(n_classes, activation="softmax", name="class_probs")(enc.output)
    return Model(enc.input, logits, name="cnn_lstm_classifier")


if __name__ == "__main__":
    m = build_encoder(122, 10)
    m.summary()
