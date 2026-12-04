"""Integration tests for Flask REST API endpoints."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from backend.app import create_app
from ml.config import INPUT_SHAPE, URBANSOUND8K_CLASSES
from ml.model import build_cnn_model


def make_wav_bytes(duration_s: float = 1.5, sr: int = 22050) -> bytes:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    waveform = 0.5 * np.sin(2 * np.pi * 750.0 * t)
    buf = io.BytesIO()
    sf.write(buf, waveform, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class TestFlaskAPI(unittest.TestCase):
    def test_missing_model_returns_503_on_predict_and_not_trained_on_health(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            class TestConfig:
                HOST = "127.0.0.1"
                PORT = 5000
                DEBUG = False
                DATABASE_PATH = tmp_path / "test.db"
                MODEL_PATH = tmp_path / "missing.keras"
                CLASS_MAPPING_PATH = tmp_path / "missing_mapping.json"
                MODEL_METADATA_PATH = tmp_path / "missing_meta.json"
                EVALUATION_RESULTS_DIR = tmp_path / "eval"
                CORS_ORIGINS = "*"
                MAX_CONTENT_LENGTH = 10 * 1024 * 1024
                ALLOWED_UPLOAD_EXTENSIONS = {".wav", ".mp3"}
                ALLOWED_LIVE_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac"}
                ALERT_HIGH_THRESHOLD = 0.65
                ALERT_MEDIUM_THRESHOLD = 0.60
                ALERT_LOW_THRESHOLD = 0.55
                ALERT_TEMPORAL_CONFIRMATIONS = 2

            app = create_app(TestConfig)
            client = app.test_client()

            health_res = client.get("/api/health")
            self.assertEqual(health_res.status_code, 200)
            self.assertFalse(health_res.get_json()["model_loaded"])

            metrics_res = client.get("/api/model-metrics")
            self.assertEqual(metrics_res.status_code, 200)
            self.assertFalse(metrics_res.get_json()["available"])

            pred_res = client.post(
                "/api/predict",
                data={"file": (io.BytesIO(make_wav_bytes()), "sample.wav")},
                content_type="multipart/form-data",
            )
            self.assertEqual(pred_res.status_code, 503)

    def test_full_end_to_end_prediction_history_analytics_and_alerts(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            model_path = tmp_path / "cnn_test.keras"
            mapping_path = tmp_path / "class_mapping.json"
            meta_path = tmp_path / "model_metadata.json"

            # Build and save a real Keras CNN model inside tmp_path strictly for integration testing
            model = build_cnn_model(input_shape=INPUT_SHAPE, num_classes=len(URBANSOUND8K_CLASSES))
            model.save(model_path)

            mapping = {
                "index_to_key": {str(c["id"]): c["key"] for c in URBANSOUND8K_CLASSES},
                "index_to_label": {str(c["id"]): c["label"] for c in URBANSOUND8K_CLASSES},
                "key_to_index": {c["key"]: c["id"] for c in URBANSOUND8K_CLASSES},
                "classes": [
                    {"index": c["id"], "key": c["key"], "label": c["label"]}
                    for c in URBANSOUND8K_CLASSES
                ],
            }
            mapping_path.write_text(json.dumps(mapping), encoding="utf-8")
            meta_path.write_text(json.dumps({"architecture": "Test CNN"}), encoding="utf-8")

            class TestConfig:
                HOST = "127.0.0.1"
                PORT = 5000
                DEBUG = False
                DATABASE_PATH = tmp_path / "smart_city.db"
                MODEL_PATH = model_path
                CLASS_MAPPING_PATH = mapping_path
                MODEL_METADATA_PATH = meta_path
                EVALUATION_RESULTS_DIR = tmp_path / "eval"
                CORS_ORIGINS = "*"
                MAX_CONTENT_LENGTH = 10 * 1024 * 1024
                ALLOWED_UPLOAD_EXTENSIONS = {".wav", ".mp3"}
                ALLOWED_LIVE_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac"}
                ALERT_HIGH_THRESHOLD = 0.05
                ALERT_MEDIUM_THRESHOLD = 0.05
                ALERT_LOW_THRESHOLD = 0.05
                ALERT_TEMPORAL_CONFIRMATIONS = 1

            app = create_app(TestConfig)
            client = app.test_client()

            self.assertTrue(client.get("/api/health").get_json()["model_loaded"])
            self.assertEqual(client.get("/api/model-info").status_code, 200)

            # Invalid extension rejected cleanly
            bad_res = client.post(
                "/api/predict",
                data={"file": (io.BytesIO(b"not audio"), "bad.txt")},
                content_type="multipart/form-data",
            )
            self.assertEqual(bad_res.status_code, 400)

            # Valid WAV upload
            ok_res = client.post(
                "/api/predict",
                data={"file": (io.BytesIO(make_wav_bytes()), "traffic.wav")},
                content_type="multipart/form-data",
            )
            self.assertEqual(ok_res.status_code, 200)
            payload = ok_res.get_json()
            self.assertIn("predicted_class", payload)
            self.assertEqual(len(payload["probabilities"]), len(URBANSOUND8K_CLASSES))

            # Live chunk endpoint
            live_res = client.post(
                "/api/predict/live",
                data={"file": (io.BytesIO(make_wav_bytes()), "chunk.wav")},
                content_type="multipart/form-data",
            )
            self.assertEqual(live_res.status_code, 200)

            # History & Analytics
            hist = client.get("/api/history").get_json()
            self.assertEqual(hist["count"], 2)

            analytics = client.get("/api/analytics").get_json()
            self.assertEqual(analytics["summary"]["total_classifications"], 2)

            # Alert config update
            cfg_res = client.put("/api/alert-config", json={"temporal_confirmations": 3})
            self.assertEqual(cfg_res.status_code, 200)
            self.assertEqual(cfg_res.get_json()["temporal_confirmations"], 3)


if __name__ == "__main__":
    unittest.main()
