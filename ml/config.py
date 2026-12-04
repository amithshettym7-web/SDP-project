"""Centralized configuration for audio preprocessing, dataset handling, and CNN training.

Keeping these parameters in one module guarantees that feature extraction during
training, evaluation, and real-time Flask inference uses identical transformations.
"""

from pathlib import Path

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Directories
DATASET_DIR = BASE_DIR / "dataset" / "UrbanSound8K"
METADATA_CSV = DATASET_DIR / "metadata" / "UrbanSound8K.csv"
AUDIO_DIR = DATASET_DIR / "audio"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"
EVALUATION_RESULTS_DIR = BASE_DIR / "evaluation_results"

# Saved artifact paths
MODEL_PATH = SAVED_MODELS_DIR / "cnn_urbansound8k.keras"
CLASS_MAPPING_PATH = SAVED_MODELS_DIR / "class_mapping.json"
MODEL_METADATA_PATH = SAVED_MODELS_DIR / "model_metadata.json"

# Evaluation output paths
METRICS_JSON_PATH = EVALUATION_RESULTS_DIR / "metrics.json"
CLASSIFICATION_REPORT_PATH = EVALUATION_RESULTS_DIR / "classification_report.txt"
CONFUSION_MATRIX_PATH = EVALUATION_RESULTS_DIR / "confusion_matrix.png"
TRAINING_CURVES_PATH = EVALUATION_RESULTS_DIR / "training_curves.png"
TRAINING_HISTORY_JSON_PATH = EVALUATION_RESULTS_DIR / "training_history.json"

# Reproducibility
RANDOM_SEED = 42

# Audio & Mel Spectrogram parameters
SAMPLE_RATE = 22050
DURATION_SECONDS = 4.0
TARGET_NUM_SAMPLES = int(SAMPLE_RATE * DURATION_SECONDS)  # 88,200 samples
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
FMAX = 8000
EXPECTED_FRAMES = 1 + (TARGET_NUM_SAMPLES // HOP_LENGTH)  # 173 frames
INPUT_SHAPE = (N_MELS, EXPECTED_FRAMES, 1)

# Minimum RMS energy to consider an audio chunk non-silent during live monitoring
MIN_LIVE_AUDIO_RMS = 0.002

# Official UrbanSound8K 10 classes (ordered by official classID 0..9)
URBANSOUND8K_CLASSES = [
    {"id": 0, "key": "air_conditioner", "label": "Air Conditioner"},
    {"id": 1, "key": "car_horn", "label": "Car Horn"},
    {"id": 2, "key": "children_playing", "label": "Children Playing"},
    {"id": 3, "key": "dog_bark", "label": "Dog Bark"},
    {"id": 4, "key": "drilling", "label": "Drilling"},
    {"id": 5, "key": "engine_idling", "label": "Engine Idling"},
    {"id": 6, "key": "gun_shot", "label": "Gun Shot"},
    {"id": 7, "key": "jackhammer", "label": "Jackhammer"},
    {"id": 8, "key": "siren", "label": "Siren"},
    {"id": 9, "key": "street_music", "label": "Street Music"},
]

CLASS_KEY_TO_LABEL = {item["key"]: item["label"] for item in URBANSOUND8K_CLASSES}
CLASS_ID_TO_KEY = {item["id"]: item["key"] for item in URBANSOUND8K_CLASSES}
CLASS_ID_TO_LABEL = {item["id"]: item["label"] for item in URBANSOUND8K_CLASSES}
CLASS_KEY_TO_ID = {item["key"]: item["id"] for item in URBANSOUND8K_CLASSES}

# Default official fold split (prevents Freesound fsID leakage across splits)
DEFAULT_TRAIN_FOLDS = [1, 2, 3, 4, 5, 6, 7, 8]
DEFAULT_VAL_FOLDS = [9]
DEFAULT_TEST_FOLDS = [10]

# Training defaults
DEFAULT_EPOCHS = 50
DEFAULT_BATCH_SIZE = 32
DEFAULT_LEARNING_RATE = 1e-3
