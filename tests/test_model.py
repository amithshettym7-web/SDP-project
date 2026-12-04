"""Unit tests for CNN architecture build, save/load, and dataset leakage checks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import INPUT_SHAPE, URBANSOUND8K_CLASSES
from ml.dataset import split_metadata_by_folds
from ml.model import build_cnn_model


class TestModelAndDataset(unittest.TestCase):
    def test_cnn_build_save_load_and_predict(self):
        model = build_cnn_model(input_shape=INPUT_SHAPE, num_classes=len(URBANSOUND8K_CLASSES))
        dummy_x = np.random.randn(2, *INPUT_SHAPE).astype(np.float32)
        preds = model.predict(dummy_x, verbose=0)
        self.assertEqual(preds.shape, (2, len(URBANSOUND8K_CLASSES)))
        np.testing.assert_allclose(np.sum(preds, axis=1), np.ones(2), atol=1e-5)

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / "test_cnn.keras"
            model.save(model_path)
            from tensorflow import keras

            reloaded = keras.models.load_model(model_path)
            reloaded_preds = reloaded.predict(dummy_x, verbose=0)
            np.testing.assert_allclose(preds, reloaded_preds, atol=1e-5)

    def test_fold_split_prevents_source_leakage(self):
        df = pd.DataFrame(
            [
                {"slice_file_name": "a1.wav", "fsID": 100, "fold": 1, "classID": 8, "class": "siren"},
                {"slice_file_name": "a2.wav", "fsID": 100, "fold": 1, "classID": 8, "class": "siren"},
                {"slice_file_name": "b1.wav", "fsID": 200, "fold": 9, "classID": 1, "class": "car_horn"},
                {"slice_file_name": "c1.wav", "fsID": 300, "fold": 10, "classID": 5, "class": "engine_idling"},
            ]
        )
        train_df, val_df, test_df = split_metadata_by_folds(df, [1], [9], [10])
        self.assertEqual(len(train_df), 2)
        self.assertEqual(len(val_df), 1)
        self.assertEqual(len(test_df), 1)

        # Simulate leakage across folds and verify assertion fires
        leaked_df = pd.DataFrame(
            [
                {"slice_file_name": "a1.wav", "fsID": 100, "fold": 1, "classID": 8, "class": "siren"},
                {"slice_file_name": "a2.wav", "fsID": 100, "fold": 10, "classID": 8, "class": "siren"},
                {"slice_file_name": "b1.wav", "fsID": 200, "fold": 9, "classID": 1, "class": "car_horn"},
            ]
        )
        with self.assertRaises(AssertionError):
            split_metadata_by_folds(leaked_df, [1], [9], [10])


if __name__ == "__main__":
    unittest.main()
