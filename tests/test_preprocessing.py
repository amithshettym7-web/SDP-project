"""Unit tests for audio loading, padding/trimming, and Mel Spectrogram extraction."""

from __future__ import annotations

import io
import unittest

import numpy as np
import soundfile as sf

from ml.config import EXPECTED_FRAMES, INPUT_SHAPE, N_MELS, SAMPLE_RATE, TARGET_NUM_SAMPLES
from ml.preprocessing import (
    AudioProcessingError,
    extract_mel_spectrogram,
    pad_or_trim_audio,
    preprocess_audio_bytes,
)


def make_sine_wav_bytes(freq_hz: float = 440.0, duration_s: float = 2.0, sr: int = 16000) -> bytes:
    t = np.linspace(0, duration_s, int(sr * duration_s), endpoint=False, dtype=np.float32)
    waveform = 0.5 * np.sin(2 * np.pi * freq_hz * t)
    buf = io.BytesIO()
    sf.write(buf, waveform, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class TestPreprocessing(unittest.TestCase):
    def test_pad_or_trim_short_and_long(self):
        short_wave = np.ones(1000, dtype=np.float32)
        padded = pad_or_trim_audio(short_wave, TARGET_NUM_SAMPLES)
        self.assertEqual(len(padded), TARGET_NUM_SAMPLES)

        long_wave = np.ones(TARGET_NUM_SAMPLES + 5000, dtype=np.float32)
        trimmed = pad_or_trim_audio(long_wave, TARGET_NUM_SAMPLES)
        self.assertEqual(len(trimmed), TARGET_NUM_SAMPLES)

    def test_extract_mel_spectrogram_shape_and_normalization(self):
        t = np.linspace(0, 4.0, TARGET_NUM_SAMPLES, endpoint=False, dtype=np.float32)
        wave = 0.4 * np.sin(2 * np.pi * 880.0 * t)
        spec = extract_mel_spectrogram(wave)
        self.assertEqual(spec.shape, (N_MELS, EXPECTED_FRAMES, 1))
        self.assertEqual(spec.shape, INPUT_SHAPE)
        self.assertAlmostEqual(float(np.mean(spec)), 0.0, places=4)
        self.assertAlmostEqual(float(np.std(spec)), 1.0, places=3)

    def test_preprocess_wav_bytes_resamples_correctly(self):
        wav_bytes = make_sine_wav_bytes(freq_hz=660.0, duration_s=1.5, sr=16000)
        features, duration, rms = preprocess_audio_bytes(wav_bytes, filename="tone.wav")
        self.assertEqual(features.shape, INPUT_SHAPE)
        self.assertAlmostEqual(duration, 1.5, places=2)
        self.assertGreater(rms, 0.1)

    def test_empty_bytes_raises_audio_processing_error(self):
        with self.assertRaises(AudioProcessingError):
            preprocess_audio_bytes(b"", filename="empty.wav")


if __name__ == "__main__":
    unittest.main()
