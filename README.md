# SMART CITY AUDIO INTELLIGENCE
### Real-Time Audio Classification for Intelligent Traffic and Road Monitoring

An end-to-end AI-powered Smart City Audio Intelligence System built with **TensorFlow/Keras (2D CNN)**, **Librosa**, **Flask**, **SQLite**, and **React (Vite + Recharts)**. The system captures live microphone streams or uploaded audio files (`.wav`, `.mp3`), extracts normalized Mel Spectrograms, classifies environmental sounds across 10 UrbanSound8K classes, applies confidence-gated and temporally confirmed alert rules, and visualizes analytics on a modern dark-themed monitoring dashboard.

---

## 1. Project Description

Smart City Audio Intelligence provides acoustic situational awareness for urban intersections, highways, and public zones. Rather than replacing visual traffic sensors, it adds a lightweight, privacy-preserving audio intelligence layer capable of detecting sirens, car horns, idling engines, construction equipment, and ambient urban noise.

> **Important Responsible-AI Disclaimer**:  
> Model predictions identify acoustic patterns from the UrbanSound8K taxonomy (e.g., `Siren`, `Car Horn`). A `Siren` prediction **does not** identify a specific emergency vehicle (such as an ambulance vs. fire truck) and **does not** confirm a real-world road accident or verified emergency. All alerts are explicitly labeled as **AI-detected sound events** requiring human verification.

---

## 2. Problem Statement

Camera-based traffic monitoring struggles in low visibility, severe weather, nighttime glare, and blind corners. Acoustic events—such as approaching sirens or persistent honking—often propagate around physical obstructions before visual line-of-sight is available. An automated audio classification pipeline enables affordable, continuous monitoring of traffic and environmental soundscapes.

---

## 3. Objectives

- Build a reproducible, leakage-free **2D CNN** training and evaluation pipeline on **UrbanSound8K**.
- Ensure **100% preprocessing parity** between offline training and live Flask inference.
- Support both **real-time browser microphone streaming** (encoded as WAV PCM in-browser, zero `ffmpeg` dependency) and **WAV/MP3 file uploads**.
- Implement an **intelligent alert engine** with configurable confidence thresholds and multi-frame temporal confirmation.
- Persist classification and alert history in **SQLite** and visualize real metrics and analytics in **React**.

---

## 4. Key Features

- **7-Page Dark-Mode Smart City Dashboard**: Overview, Live Monitoring, Audio Classification, Analytics, Alert History, Model Performance, and About Project.
- **Live Microphone Monitoring**: Real-time `<canvas>` waveform visualizer (`AnalyserNode`) + 3-second WAV chunk classification.
- **File Upload Classification**: Drag-and-drop `.wav`/`.mp3` analyzer with built-in audio player and 10-class probability breakdown.
- **Intelligent Alert Engine**:
  - `HIGH`: Siren prediction
  - `MEDIUM`: Car Horn prediction
  - `LOW`: Other environmental sound predictions
  - Configurable thresholds + consecutive-frame temporal confirmation to suppress transient noise.
- **Genuine Model Evaluation**: Displays real test metrics, confusion matrix, and training curves generated from `ml/evaluate.py` (never fabricated).

---

## 5. Technology Stack

| Layer | Technologies |
|---|---|
| **AI / Deep Learning** | Python, TensorFlow / Keras (2D CNN), Librosa, NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn |
| **Backend API** | Python Flask, Flask-CORS, Gunicorn, REST API |
| **Database** | SQLite (`classification_history`, `alert_history`) |
| **Frontend UI** | React.js, Vite, JavaScript, HTML5/CSS3, Recharts, Lucide React Icons |

---

## 6. System Architecture

```text
Microphone / Audio Upload
          |
          v
React Frontend (Vite + Web Audio WAV Encoder + Recharts)
          |
          v
Flask REST API (/api/predict, /api/predict/live)
          |
          v
Audio Preprocessing (Mono, 22,050 Hz, 4.0s Pad/Center-Trim)
          |
          v
Mel Spectrogram Extraction (128 x 173 x 1, Z-Score Normalized)
          |
          v
Trained 2D CNN Model (TensorFlow / Keras)
          |
          v
Sound Classification (10 Classes + Probabilities)
          |
          v
Alert Processing (Confidence Thresholds + Temporal Confirmation)
          |
          v
SQLite Database -> React Dashboard
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for detailed architecture notes.

---

## 7. Dataset Details (UrbanSound8K)

- **Source**: https://urbansounddataset.weebly.com/urbansound8k.html
- **Size**: 8,732 labeled urban sound excerpts (<= 4 seconds each) across 10 classes.
- **Classes**:
  1. Air Conditioner (`air_conditioner`)
  2. Car Horn (`car_horn`)
  3. Children Playing (`children_playing`)
  4. Dog Bark (`dog_bark`)
  5. Drilling (`drilling`)
  6. Engine Idling (`engine_idling`)
  7. Gun Shot (`gun_shot`)
  8. Jackhammer (`jackhammer`)
  9. Siren (`siren`)
  10. Street Music (`street_music`)
- **Leakage Prevention**: UrbanSound8K groups all slices from the same original Freesound recording (`fsID`) into one official fold (`fold1`–`fold10`). Training uses **Folds 1–8**, Validation uses **Fold 9**, and Testing uses **Fold 10**, with automated `fsID` disjointness verification in `ml/dataset.py`.

---

## 8. CNN Model Architecture

- **Input**: `(128, 173, 1)` normalized log-Mel Spectrogram
- **Feature Extractor**: 4 convolutional blocks (`32 -> 64 -> 128 -> 256` filters, `3x3` kernels, `BatchNormalization`, `ReLU`, `MaxPooling2D`, `Dropout`), followed by `GlobalAveragePooling2D`
- **Classifier Head**: `Dense(128)` + `BatchNormalization` + `ReLU` + `Dropout(0.4)` + `Dense(10, softmax)`
- **Training Configuration**: `Adam`, `categorical_crossentropy`, balanced class weights, `EarlyStopping`, `ReduceLROnPlateau`, `ModelCheckpoint`, reproducible seed `42`.

---

## 9. Project Structure

```text
├── backend/
│   ├── app.py                  # Flask app factory & server entrypoint
│   ├── config.py               # Environment & threshold settings
│   ├── routes/                 # Modular REST API blueprints
│   ├── services/               # Model singleton, Alert engine, SQLite service
│   └── utils/                  # Upload & payload validators
├── ml/
│   ├── config.py               # Shared audio/spectrogram constants
│   ├── preprocessing.py        # Audio decode, pad/trim, Mel Spectrogram extraction
│   ├── dataset.py              # UrbanSound8K loader & fold-based leakage guard
│   ├── model.py                # 2D CNN architecture
│   ├── train.py                # Reproducible training pipeline
│   └── evaluate.py             # Held-out test fold evaluation & plots
├── frontend/                   # React + Vite Smart City dashboard
├── dataset/                    # Place UrbanSound8K here (see dataset/README.md)
├── saved_models/               # Generated cnn_urbansound8k.keras & class_mapping.json
├── evaluation_results/         # Generated metrics.json, confusion_matrix.png, training_curves.png
├── database/                   # Auto-initialized SQLite database
├── tests/                      # Unit & integration test suite
└── docs/                       # Architecture & deployment guides
```

---

## 10. Installation & Setup (Windows PowerShell)

### Backend & ML Setup

```powershell
# 1. Create and activate virtual environment (optional if packages already installed globally)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Copy environment template
Copy-Item .env.example .env
```

### Frontend Setup

```powershell
cd frontend
npm install
Copy-Item .env.example .env
cd ..
```

---

## 11. Training & Evaluation Instructions

1. Download **UrbanSound8K** from https://urbansounddataset.weebly.com/urbansound8k.html and extract it so `dataset/UrbanSound8K/metadata/UrbanSound8K.csv` and `dataset/UrbanSound8K/audio/fold1..fold10` exist.
2. Run training (which automatically runs held-out Fold 10 evaluation at the end):

```powershell
python -m ml.train --epochs 50 --batch-size 32
```

3. To re-run evaluation independently:

```powershell
python -m ml.evaluate
```

Generated outputs:
- `saved_models/cnn_urbansound8k.keras`
- `saved_models/class_mapping.json`
- `saved_models/model_metadata.json`
- `evaluation_results/metrics.json`
- `evaluation_results/classification_report.txt`
- `evaluation_results/confusion_matrix.png`
- `evaluation_results/training_curves.png`

---

## 12. Running the Application (Windows PowerShell)

**Terminal 1 — Start Flask Backend (`http://127.0.0.1:5000`):**

```powershell
python -m backend.app
```

**Terminal 2 — Start React Frontend (`http://localhost:5173`):**

```powershell
cd frontend
npm run dev
```

Open `http://localhost:5173` in Chrome/Edge.

---

## 13. REST API Documentation

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/health` | API status, model readiness, database path |
| `POST` | `/api/predict` | Classify uploaded `.wav` or `.mp3` (`multipart/form-data`, key `file`) |
| `POST` | `/api/predict/live` | Classify live microphone audio chunk (`multipart/form-data`, key `file`) |
| `GET` | `/api/history` | Query classification history (`?limit=50&input_type=all&class_key=all`) |
| `GET` | `/api/analytics` | Summary counters, class distribution, confidence buckets, recent activity |
| `GET` | `/api/alerts` | List AI-detected alerts (`?severity=ALL&search=`) |
| `PATCH` | `/api/alerts/<id>/acknowledge` | Acknowledge an alert |
| `GET/PUT` | `/api/alert-config` | View or update confidence thresholds & temporal confirmations |
| `GET` | `/api/model-info` | Model load state, classes, and training metadata |
| `GET` | `/api/model-metrics` | Real evaluation metrics from `evaluation_results/metrics.json` |
| `GET` | `/api/results/<filename>` | Serve saved evaluation PNG plots |

### Sample PowerShell API Test Commands

```powershell
# Health check
Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/health" -Method Get

# Upload an audio file for classification
curl.exe -X POST "http://127.0.0.1:5000/api/predict" -F "file=@path\to\sample.wav"

# Fetch analytics and alerts
Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/analytics" -Method Get
Invoke-RestMethod -Uri "http://127.0.0.1:5000/api/alerts?severity=HIGH" -Method Get
```

---

## 14. Running Tests

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

---

## 15. Screenshots

Add screenshots of your local dashboard demonstration under `docs/screenshots/` after training:
- Overview Dashboard (`docs/screenshots/overview.png`)
- Live Monitoring Waveform & Alerts (`docs/screenshots/live_monitoring.png`)
- Audio Classification & Probability Distribution (`docs/screenshots/classification.png`)
- Model Performance & Confusion Matrix (`docs/screenshots/model_performance.png`)

---

## 16. Deployment

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for step-by-step **Vercel (Frontend)** and **Render (Backend)** deployment instructions, HTTPS microphone requirements, and hosting resource considerations.

---

## 17. Future Scope

- Edge deployment on Raspberry Pi / NVIDIA Jetson roadside acoustic nodes.
- Pretrained audio embeddings (YAMNet / PANNs) for improved robustness under noisy traffic conditions.
- Multi-microphone direction-of-arrival (DoA) estimation.
- Integration with smart-city CCTV and traffic-signal priority dashboards.

---

## 18. Team Members

- **Ayushmann sharma**
- **Amith Shetty M**
- **Basav Kumar**
- **Bapu Gonda**
