# System Architecture

## End-to-End Processing Pipeline

```text
Microphone / Audio Upload
          |
          v
React Frontend (Vite + Recharts + Web Audio WAV Encoder)
          |
          v
Flask REST API (/api/predict, /api/predict/live)
          |
          v
Audio Preprocessing (Mono, 22,050 Hz, 4.0s Pad/Center-Trim)
          |
          v
Mel Spectrogram Extraction (128 Mel Bands, 173 Frames, Z-Score Normalized)
          |
          v
Trained 2D CNN Model (4 Conv2D Blocks + BatchNorm + GAP + Dense)
          |
          v
Sound Classification (10 UrbanSound8K Classes + Softmax Probabilities)
          |
          v
Alert Processing (Confidence Thresholds + Live Temporal Confirmation)
          |
          v
SQLite Database (classification_history & alert_history)
          |
          v
React Dashboard (Live Feed, Analytics, Alert History, Model Performance)
```

## Leakage-Free Training Design

UrbanSound8K slices originating from the same Freesound recording share a common `fsID`. Splitting randomly across clips leaks acoustic signatures between training and evaluation sets. `ml/dataset.py` strictly splits by the official folds (Folds 1–8 Train, Fold 9 Validation, Fold 10 Test) and programmatically asserts disjoint `fsID` sets across all splits.

## Inference Parity

Both `ml/train.py` and `backend/services/model_service.py` call `ml/preprocessing.py` and `ml/config.py`, guaranteeing identical sample rate, FFT window, hop length, mel band count, frame width, and normalization between training and live predictions.
