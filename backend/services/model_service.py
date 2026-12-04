"""Singleton model loader and inference service for the trained UrbanSound8K CNN."""

from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ml.config import BASE_DIR, MIN_LIVE_AUDIO_RMS
from ml.preprocessing import preprocess_audio_bytes

os.environ.setdefault("KERAS_HOME", str(BASE_DIR / ".keras_cache"))

from tensorflow import keras


class ModelNotLoadedError(RuntimeError):
    """Raised when inference is requested before a trained model is available."""


class ModelService:
    """Loads the trained Keras model once at startup and serves thread-safe predictions."""

    def __init__(
        self,
        model_path: Path,
        class_mapping_path: Path,
        model_metadata_path: Path,
    ) -> None:
        self.model_path = Path(model_path)
        self.class_mapping_path = Path(class_mapping_path)
        self.model_metadata_path = Path(model_metadata_path)

        self._lock = threading.Lock()
        self._model: Optional[keras.Model] = None
        self._class_mapping: Optional[Dict[str, Any]] = None
        self._model_metadata: Optional[Dict[str, Any]] = None
        self._load_error: Optional[str] = None

        self.load()

    def load(self) -> bool:
        """Load the saved model and class mapping if present on disk."""
        with self._lock:
            self._model = None
            self._class_mapping = None
            self._model_metadata = None
            self._load_error = None

            if not self.model_path.exists():
                self._load_error = (
                    f"Trained model file not found at '{self.model_path}'. "
                    "Download UrbanSound8K and run `python -m ml.train` to train the model."
                )
                return False

            if not self.class_mapping_path.exists():
                self._load_error = (
                    f"Class mapping file not found at '{self.class_mapping_path}'. "
                    "Run `python -m ml.train` to generate the model and class mapping."
                )
                return False

            try:
                self._model = keras.models.load_model(self.model_path)
                self._class_mapping = json.loads(
                    self.class_mapping_path.read_text(encoding="utf-8")
                )
                if self.model_metadata_path.exists():
                    self._model_metadata = json.loads(
                        self.model_metadata_path.read_text(encoding="utf-8")
                    )
                return True
            except Exception as exc:
                self._model = None
                self._load_error = f"Failed to load saved model: {exc}"
                return False

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._class_mapping is not None

    @property
    def load_error(self) -> Optional[str]:
        return self._load_error

    def get_model_info(self) -> Dict[str, Any]:
        """Return model loading status, class list, and training metadata."""
        classes = self._class_mapping.get("classes", []) if self._class_mapping else []
        return {
            "model_loaded": self.is_loaded,
            "model_path": str(self.model_path),
            "load_error": self._load_error,
            "classes": classes,
            "metadata": self._model_metadata,
        }

    def predict_audio_bytes(
        self,
        audio_bytes: bytes,
        filename: str = "audio.wav",
    ) -> Dict[str, Any]:
        """Preprocess incoming audio bytes and run CNN classification."""
        if not self.is_loaded:
            raise ModelNotLoadedError(
                self._load_error
                or "Trained model is not loaded. Run `python -m ml.train` first."
            )

        features, duration, rms = preprocess_audio_bytes(audio_bytes, filename=filename)
        batch = np.expand_dims(features, axis=0)

        with self._lock:
            assert self._model is not None and self._class_mapping is not None
            raw_probs = self._model.predict(batch, verbose=0)[0]
            index_to_key: Dict[str, str] = self._class_mapping["index_to_key"]
            index_to_label: Dict[str, str] = self._class_mapping["index_to_label"]

        probs_list: List[Dict[str, Any]] = []
        for idx, prob in enumerate(raw_probs):
            key = index_to_key[str(idx)]
            label = index_to_label[str(idx)]
            prob_float = float(prob)
            probs_list.append(
                {
                    "index": idx,
                    "key": key,
                    "label": label,
                    "probability": round(prob_float, 6),
                    "percentage": round(prob_float * 100.0, 2),
                }
            )

        probs_sorted = sorted(probs_list, key=lambda item: item["probability"], reverse=True)
        top = probs_sorted[0]

        return {
            "predicted_class": top["label"],
            "class_key": top["key"],
            "confidence": top["percentage"],
            "confidence_score": top["probability"],
            "probabilities": probs_sorted,
            "audio_duration": round(float(duration), 3),
            "rms_energy": round(float(rms), 6),
            "is_silent": bool(rms < MIN_LIVE_AUDIO_RMS),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
