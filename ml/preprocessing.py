"""Audio loading, validation, normalization, and Mel Spectrogram feature extraction.

All training, evaluation, and inference code paths use these functions so that
feature shapes, sample rates, and scaling remain strictly consistent.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Tuple, Union

import librosa
import numpy as np
import soundfile as sf

from ml.config import (
    EXPECTED_FRAMES,
    FMAX,
    HOP_LENGTH,
    INPUT_SHAPE,
    N_FFT,
    N_MELS,
    SAMPLE_RATE,
    TARGET_NUM_SAMPLES,
)


class AudioProcessingError(ValueError):
    """Raised when an audio file or buffer cannot be decoded or processed."""


def load_audio_from_path(
    file_path: Union[str, Path],
    sample_rate: int = SAMPLE_RATE,
) -> Tuple[np.ndarray, float]:
    """Load an audio file from disk as mono float32 waveform.

    Returns:
        Tuple of (waveform_1d, original_duration_seconds).
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise AudioProcessingError(f"Audio file not found: {path}")

    try:
        audio, orig_sr = sf.read(str(path), dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        original_duration = float(len(audio) / orig_sr) if orig_sr > 0 else 0.0
        if orig_sr != sample_rate and len(audio) > 0:
            audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sample_rate)
    except Exception:
        # Fallback to librosa loader for edge encodings
        try:
            audio, sr = librosa.load(str(path), sr=sample_rate, mono=True)
            original_duration = float(len(audio) / sr) if sr > 0 else 0.0
        except Exception as exc:
            raise AudioProcessingError(f"Failed to decode audio file '{path.name}': {exc}") from exc

    if audio is None or len(audio) == 0:
        raise AudioProcessingError(f"Audio file '{path.name}' contains no audio samples.")

    return np.asarray(audio, dtype=np.float32), original_duration


def load_audio_from_bytes(
    audio_bytes: bytes,
    filename: str = "audio.wav",
    sample_rate: int = SAMPLE_RATE,
) -> Tuple[np.ndarray, float]:
    """Decode raw audio bytes (WAV/MP3/FLAC/OGG) into a mono float32 waveform.

    Returns:
        Tuple of (waveform_1d, original_duration_seconds).
    """
    if not audio_bytes:
        raise AudioProcessingError("Empty audio payload received.")

    buffer = io.BytesIO(audio_bytes)
    try:
        audio, orig_sr = sf.read(buffer, dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        original_duration = float(len(audio) / orig_sr) if orig_sr > 0 else 0.0
        if orig_sr != sample_rate and len(audio) > 0:
            audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=sample_rate)
    except Exception as sf_exc:
        # Fallback to librosa if soundfile cannot open the stream
        buffer.seek(0)
        try:
            audio, sr = librosa.load(buffer, sr=sample_rate, mono=True)
            original_duration = float(len(audio) / sr) if sr > 0 else 0.0
        except Exception as lr_exc:
            raise AudioProcessingError(
                f"Unsupported or corrupted audio '{filename}': {sf_exc}; fallback failed: {lr_exc}"
            ) from lr_exc

    if audio is None or len(audio) == 0:
        raise AudioProcessingError(f"Audio '{filename}' contains zero samples.")

    if not np.all(np.isfinite(audio)):
        raise AudioProcessingError(f"Audio '{filename}' contains non-finite values.")

    return np.asarray(audio, dtype=np.float32), original_duration


def pad_or_trim_audio(
    waveform: np.ndarray,
    target_length: int = TARGET_NUM_SAMPLES,
) -> np.ndarray:
    """Pad shorter waveforms with zeros or center-trim longer waveforms."""
    current_length = len(waveform)
    if current_length == target_length:
        return waveform.astype(np.float32, copy=False)

    if current_length < target_length:
        pad_total = target_length - current_length
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        return np.pad(waveform, (pad_left, pad_right), mode="constant").astype(np.float32)

    # Center-trim longer recordings to preserve primary event energy
    start = (current_length - target_length) // 2
    return waveform[start : start + target_length].astype(np.float32)


def compute_rms_energy(waveform: np.ndarray) -> float:
    """Compute root-mean-square amplitude of a 1D waveform."""
    if len(waveform) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))


def extract_mel_spectrogram(
    waveform: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    n_mels: int = N_MELS,
    n_fft: int = N_FFT,
    hop_length: int = HOP_LENGTH,
    fmax: int = FMAX,
    target_length: int = TARGET_NUM_SAMPLES,
    expected_frames: int = EXPECTED_FRAMES,
) -> np.ndarray:
    """Convert a 1D audio waveform into a normalized (n_mels, expected_frames, 1) tensor."""
    fixed_waveform = pad_or_trim_audio(waveform, target_length=target_length)

    mel_spec = librosa.feature.melspectrogram(
        y=fixed_waveform,
        sr=sample_rate,
        n_mels=n_mels,
        n_fft=n_fft,
        hop_length=hop_length,
        fmax=fmax,
        power=2.0,
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)

    # Ensure exact temporal frame width
    if mel_db.shape[1] < expected_frames:
        pad_width = expected_frames - mel_db.shape[1]
        mel_db = np.pad(mel_db, ((0, 0), (0, pad_width)), mode="edge")
    elif mel_db.shape[1] > expected_frames:
        mel_db = mel_db[:, :expected_frames]

    # Per-sample zero-mean unit-variance normalization
    mean = float(np.mean(mel_db))
    std = float(np.std(mel_db))
    if std > 1e-6:
        normalized = (mel_db - mean) / std
    else:
        normalized = np.zeros_like(mel_db, dtype=np.float32)

    features = normalized[..., np.newaxis].astype(np.float32)
    if features.shape != (n_mels, expected_frames, 1):
        raise AudioProcessingError(
            f"Unexpected spectrogram shape {features.shape}, expected {(n_mels, expected_frames, 1)}"
        )
    return features


def preprocess_audio_file(file_path: Union[str, Path]) -> Tuple[np.ndarray, float, float]:
    """Load an audio file from disk and extract normalized Mel Spectrogram features.

    Returns:
        Tuple of (features_3d, original_duration_seconds, rms_energy).
    """
    waveform, duration = load_audio_from_path(file_path)
    rms = compute_rms_energy(waveform)
    features = extract_mel_spectrogram(waveform)
    return features, duration, rms


def preprocess_audio_bytes(
    audio_bytes: bytes,
    filename: str = "audio.wav",
) -> Tuple[np.ndarray, float, float]:
    """Load audio bytes and extract normalized Mel Spectrogram features.

    Returns:
        Tuple of (features_3d, original_duration_seconds, rms_energy).
    """
    waveform, duration = load_audio_from_bytes(audio_bytes, filename=filename)
    rms = compute_rms_energy(waveform)
    features = extract_mel_spectrogram(waveform)
    return features, duration, rms


def get_expected_input_shape() -> Tuple[int, int, int]:
    """Return the CNN input tensor shape (height, width, channels)."""
    return INPUT_SHAPE
