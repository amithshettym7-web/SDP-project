"""End-to-end training pipeline for the Smart City Audio Intelligence CNN model.

Usage:
    python -m ml.train
    python -m ml.train --epochs 50 --batch-size 32
"""

from __future__ import annotations

import argparse
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

from ml.config import (
    BASE_DIR,
    CLASS_KEY_TO_LABEL,
    CLASS_MAPPING_PATH,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEFAULT_TEST_FOLDS,
    DEFAULT_TRAIN_FOLDS,
    DEFAULT_VAL_FOLDS,
    EVALUATION_RESULTS_DIR,
    FMAX,
    HOP_LENGTH,
    INPUT_SHAPE,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    N_FFT,
    N_MELS,
    RANDOM_SEED,
    SAMPLE_RATE,
    SAVED_MODELS_DIR,
    TRAINING_HISTORY_JSON_PATH,
    URBANSOUND8K_CLASSES,
)
from ml.dataset import extract_features_for_split, load_metadata, split_metadata_by_folds

os.environ.setdefault("KERAS_HOME", str(BASE_DIR / ".keras_cache"))

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.utils import to_categorical

from ml.evaluate import evaluate_saved_model, plot_training_curves
from ml.model import build_cnn_model


def set_global_seed(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds across Python, NumPy, and TensorFlow for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def save_class_mapping(encoder: LabelEncoder, output_path: Path = CLASS_MAPPING_PATH) -> Dict[str, object]:
    """Persist index <-> class key/label mapping to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    classes: List[str] = [str(c) for c in encoder.classes_]
    mapping = {
        "index_to_key": {str(idx): key for idx, key in enumerate(classes)},
        "index_to_label": {
            str(idx): CLASS_KEY_TO_LABEL.get(key, key.replace("_", " ").title())
            for idx, key in enumerate(classes)
        },
        "key_to_index": {key: idx for idx, key in enumerate(classes)},
        "classes": [
            {
                "index": idx,
                "key": key,
                "label": CLASS_KEY_TO_LABEL.get(key, key.replace("_", " ").title()),
            }
            for idx, key in enumerate(classes)
        ],
    }
    output_path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return mapping


def train_pipeline(
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    max_samples: int | None = None,
) -> Dict[str, object]:
    """Run full training, save artifacts, and generate evaluation metrics."""
    set_global_seed(RANDOM_SEED)
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    EVALUATION_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading UrbanSound8K metadata and splitting official folds...")
    metadata_df = load_metadata()
    train_df, val_df, test_df = split_metadata_by_folds(
        metadata_df,
        train_folds=DEFAULT_TRAIN_FOLDS,
        val_folds=DEFAULT_VAL_FOLDS,
        test_folds=DEFAULT_TEST_FOLDS,
    )
    print(
        f"      Train clips: {len(train_df)} (folds {DEFAULT_TRAIN_FOLDS}), "
        f"Val clips: {len(val_df)} (fold {DEFAULT_VAL_FOLDS}), "
        f"Test clips: {len(test_df)} (fold {DEFAULT_TEST_FOLDS})"
    )

    print("[2/6] Extracting Mel Spectrogram features (consistent preprocessing)...")
    train_split = extract_features_for_split(train_df, desc="Train Mel Spectrograms", max_samples=max_samples)
    val_split = extract_features_for_split(val_df, desc="Val Mel Spectrograms", max_samples=max_samples)

    print("[3/6] Encoding class labels with LabelEncoder...")
    encoder = LabelEncoder()
    encoder.fit([item["key"] for item in URBANSOUND8K_CLASSES])

    y_train_keys = train_split.metadata["class"].astype(str).values
    y_val_keys = val_split.metadata["class"].astype(str).values
    y_train_int = encoder.transform(y_train_keys)
    y_val_int = encoder.transform(y_val_keys)

    num_classes = len(encoder.classes_)
    y_train_cat = to_categorical(y_train_int, num_classes=num_classes)
    y_val_cat = to_categorical(y_val_int, num_classes=num_classes)

    save_class_mapping(encoder, CLASS_MAPPING_PATH)

    # Handle class imbalance in UrbanSound8K (e.g., car_horn / gun_shot)
    present_classes = np.unique(y_train_int)
    weights = compute_class_weight(
        class_weight="balanced",
        classes=present_classes,
        y=y_train_int,
    )
    class_weight_dict = {int(cls_idx): float(w) for cls_idx, w in zip(present_classes, weights)}

    print("[4/6] Building 2D CNN architecture...")
    model = build_cnn_model(
        input_shape=INPUT_SHAPE,
        num_classes=num_classes,
        learning_rate=learning_rate,
    )
    model.summary()

    callbacks = [
        ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=4,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    print("[5/6] Training CNN model...")
    history = model.fit(
        train_split.X,
        y_train_cat,
        validation_data=(val_split.X, y_val_cat),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        shuffle=True,
        verbose=1,
    )

    # Ensure best model is saved
    if not MODEL_PATH.exists():
        model.save(MODEL_PATH)

    # Save training history & curves
    history_dict = {
        key: [float(v) for v in values] for key, values in history.history.items()
    }
    TRAINING_HISTORY_JSON_PATH.write_text(json.dumps(history_dict, indent=2), encoding="utf-8")
    plot_training_curves(history_dict)

    model_metadata = {
        "model_name": "Smart City Audio CNN (UrbanSound8K)",
        "architecture": "4-Block 2D CNN + BatchNorm + GlobalAveragePooling2D + Dense",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": RANDOM_SEED,
        "train_folds": list(DEFAULT_TRAIN_FOLDS),
        "val_folds": list(DEFAULT_VAL_FOLDS),
        "test_folds": list(DEFAULT_TEST_FOLDS),
        "train_samples": int(len(train_split.X)),
        "val_samples": int(len(val_split.X)),
        "epochs_requested": int(epochs),
        "epochs_completed": int(len(history_dict.get("loss", []))),
        "batch_size": int(batch_size),
        "learning_rate": float(learning_rate),
        "preprocessing": {
            "sample_rate": SAMPLE_RATE,
            "duration_seconds": 4.0,
            "n_mels": N_MELS,
            "n_fft": N_FFT,
            "hop_length": HOP_LENGTH,
            "fmax": FMAX,
            "input_shape": list(INPUT_SHAPE),
            "normalization": "per_sample_zscore",
        },
        "total_parameters": int(model.count_params()),
    }
    MODEL_METADATA_PATH.write_text(json.dumps(model_metadata, indent=2), encoding="utf-8")

    print("[6/6] Evaluating best saved model on held-out test fold...")
    metrics = evaluate_saved_model(max_samples=max_samples)
    print(f"Training complete! Test Accuracy: {metrics['accuracy']:.4f}")
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Smart City Audio Classification CNN")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=DEFAULT_LEARNING_RATE, help="Initial learning rate")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap per split for quick smoke runs",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_pipeline(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_samples=args.max_samples,
    )
