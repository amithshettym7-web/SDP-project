"""2D Convolutional Neural Network (CNN) architecture for Mel Spectrogram classification."""

from __future__ import annotations

import os
from typing import Tuple

from ml.config import BASE_DIR, DEFAULT_LEARNING_RATE, INPUT_SHAPE, URBANSOUND8K_CLASSES

# Ensure Keras writes cache inside the workspace when home directory is restricted
os.environ.setdefault("KERAS_HOME", str(BASE_DIR / ".keras_cache"))

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_cnn_model(
    input_shape: Tuple[int, int, int] = INPUT_SHAPE,
    num_classes: int = len(URBANSOUND8K_CLASSES),
    learning_rate: float = DEFAULT_LEARNING_RATE,
) -> keras.Model:
    """Build and compile a regularized 2D CNN for urban environmental sound classification."""
    inputs = keras.Input(shape=input_shape, name="mel_spectrogram")

    # Block 1
    x = layers.Conv2D(32, (3, 3), padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.2)(x)

    # Block 2
    x = layers.Conv2D(64, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.25)(x)

    # Block 3
    x = layers.Conv2D(128, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(pool_size=(2, 2))(x)
    x = layers.Dropout(0.3)(x)

    # Block 4
    x = layers.Conv2D(256, (3, 3), padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)

    # Classification head
    x = layers.Dense(128, use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(0.4)(x)

    outputs = layers.Dense(num_classes, activation="softmax", name="class_probabilities")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="smart_city_audio_cnn")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
