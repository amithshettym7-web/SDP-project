"""Evaluate the trained CNN model on the official held-out UrbanSound8K test fold.

Generates genuine, unfabricated metrics, classification report, confusion matrix,
and training/validation accuracy & loss curves inside evaluation_results/.

Usage:
    python -m ml.evaluate
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from ml.config import (
    BASE_DIR,
    CLASSIFICATION_REPORT_PATH,
    CLASS_MAPPING_PATH,
    CONFUSION_MATRIX_PATH,
    DEFAULT_TEST_FOLDS,
    EVALUATION_RESULTS_DIR,
    METRICS_JSON_PATH,
    MODEL_PATH,
    TRAINING_CURVES_PATH,
    TRAINING_HISTORY_JSON_PATH,
)
from ml.dataset import extract_features_for_split, load_metadata, split_metadata_by_folds

os.environ.setdefault("KERAS_HOME", str(BASE_DIR / ".keras_cache"))

from tensorflow import keras


def plot_training_curves(
    history: Dict[str, List[float]],
    output_path: Path = TRAINING_CURVES_PATH,
) -> Path:
    """Save side-by-side Training/Validation Accuracy and Loss graphs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs_range = range(1, len(history.get("loss", [])) + 1)

    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=150)
    fig.patch.set_facecolor("#0a101f")

    # Accuracy subplot
    ax_acc = axes[0]
    ax_acc.set_facecolor("#111a2e")
    if "accuracy" in history:
        ax_acc.plot(epochs_range, history["accuracy"], label="Train Accuracy", color="#38bdf8", linewidth=2.2)
    if "val_accuracy" in history:
        ax_acc.plot(epochs_range, history["val_accuracy"], label="Validation Accuracy", color="#22d3ee", linestyle="--", linewidth=2.2)
    ax_acc.set_title("Model Accuracy", color="#f8fafc", fontsize=13, fontweight="bold")
    ax_acc.set_xlabel("Epoch", color="#cbd5e1")
    ax_acc.set_ylabel("Accuracy", color="#cbd5e1")
    ax_acc.grid(True, alpha=0.2, color="#64748b")
    ax_acc.legend(frameon=False)

    # Loss subplot
    ax_loss = axes[1]
    ax_loss.set_facecolor("#111a2e")
    if "loss" in history:
        ax_loss.plot(epochs_range, history["loss"], label="Train Loss", color="#3b82f6", linewidth=2.2)
    if "val_loss" in history:
        ax_loss.plot(epochs_range, history["val_loss"], label="Validation Loss", color="#f59e0b", linestyle="--", linewidth=2.2)
    ax_loss.set_title("Model Loss", color="#f8fafc", fontsize=13, fontweight="bold")
    ax_loss.set_xlabel("Epoch", color="#cbd5e1")
    ax_loss.set_ylabel("Categorical Crossentropy Loss", color="#cbd5e1")
    ax_loss.grid(True, alpha=0.2, color="#64748b")
    ax_loss.legend(frameon=False)

    plt.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_confusion_matrix(
    cm: np.ndarray,
    class_labels: List[str],
    output_path: Path = CONFUSION_MATRIX_PATH,
) -> Path:
    """Save confusion matrix heatmap figure."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(11, 9), dpi=150)
    fig.patch.set_facecolor("#0a101f")
    ax.set_facecolor("#111a2e")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
        cbar=True,
        ax=ax,
        linewidths=0.5,
        linecolor="#1e293b",
    )
    ax.set_title("Confusion Matrix (UrbanSound8K Test Fold)", color="#f8fafc", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Predicted Class", color="#cbd5e1", fontsize=11)
    ax.set_ylabel("True Class", color="#cbd5e1", fontsize=11)
    plt.xticks(rotation=35, ha="right", color="#e2e8f0")
    plt.yticks(rotation=0, color="#e2e8f0")

    plt.tight_layout()
    fig.savefig(output_path, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return output_path


def evaluate_saved_model(
    model_path: Path = MODEL_PATH,
    class_mapping_path: Path = CLASS_MAPPING_PATH,
    max_samples: Optional[int] = None,
) -> Dict[str, object]:
    """Evaluate a saved Keras CNN model on the official held-out test fold."""
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. Run `python -m ml.train` first."
        )
    if not class_mapping_path.exists():
        raise FileNotFoundError(
            f"Class mapping not found at '{class_mapping_path}'. Run `python -m ml.train` first."
        )

    EVALUATION_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mapping = json.loads(class_mapping_path.read_text(encoding="utf-8"))
    key_to_index: Dict[str, int] = mapping["key_to_index"]
    ordered_classes = sorted(mapping["classes"], key=lambda c: c["index"])
    ordered_keys = [c["key"] for c in ordered_classes]
    ordered_labels = [c["label"] for c in ordered_classes]
    label_indices = [c["index"] for c in ordered_classes]

    metadata_df = load_metadata()
    _, _, test_df = split_metadata_by_folds(metadata_df, test_folds=DEFAULT_TEST_FOLDS)
    test_split = extract_features_for_split(test_df, desc="Test Mel Spectrograms", max_samples=max_samples)

    y_true = np.array([key_to_index[str(k)] for k in test_split.metadata["class"]], dtype=np.int32)
    model = keras.models.load_model(model_path)
    y_probs = model.predict(test_split.X, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    accuracy = float(accuracy_score(y_true, y_pred))
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_indices, average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=label_indices, average="weighted", zero_division=0
    )
    per_prec, per_rec, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=label_indices, average=None, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=label_indices)
    report_str = classification_report(
        y_true,
        y_pred,
        labels=label_indices,
        target_names=ordered_labels,
        digits=4,
        zero_division=0,
    )

    plot_confusion_matrix(cm, ordered_labels, CONFUSION_MATRIX_PATH)

    training_history: Optional[Dict[str, List[float]]] = None
    if TRAINING_HISTORY_JSON_PATH.exists():
        training_history = json.loads(TRAINING_HISTORY_JSON_PATH.read_text(encoding="utf-8"))
        plot_training_curves(training_history, TRAINING_CURVES_PATH)

    metrics_payload: Dict[str, object] = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_folds": list(DEFAULT_TEST_FOLDS),
        "test_samples": int(len(y_true)),
        "accuracy": round(accuracy, 6),
        "precision_macro": round(float(precision_macro), 6),
        "recall_macro": round(float(recall_macro), 6),
        "f1_macro": round(float(f1_macro), 6),
        "precision_weighted": round(float(precision_weighted), 6),
        "recall_weighted": round(float(recall_weighted), 6),
        "f1_weighted": round(float(f1_weighted), 6),
        "class_labels": ordered_labels,
        "class_keys": ordered_keys,
        "confusion_matrix": cm.tolist(),
        "per_class_metrics": [
            {
                "index": int(idx),
                "key": ordered_keys[i],
                "label": ordered_labels[i],
                "precision": round(float(per_prec[i]), 6),
                "recall": round(float(per_rec[i]), 6),
                "f1_score": round(float(per_f1[i]), 6),
                "support": int(per_sup[i]),
            }
            for i, idx in enumerate(label_indices)
        ],
        "classification_report_text": report_str,
        "training_history": training_history,
        "artifacts": {
            "confusion_matrix_image": CONFUSION_MATRIX_PATH.name,
            "training_curves_image": TRAINING_CURVES_PATH.name if training_history else None,
            "classification_report_file": CLASSIFICATION_REPORT_PATH.name,
        },
    }

    METRICS_JSON_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    CLASSIFICATION_REPORT_PATH.write_text(report_str, encoding="utf-8")
    print(report_str)
    return metrics_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved CNN model on UrbanSound8K test fold")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on test samples for smoke testing",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_saved_model(max_samples=args.max_samples)
