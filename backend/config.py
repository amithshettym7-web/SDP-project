"""Configuration settings for the Flask REST API."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Config:
    """Application configuration loaded from environment variables with safe defaults."""

    HOST: str = os.getenv("FLASK_HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", os.getenv("FLASK_PORT", "5000")))
    DEBUG: bool = os.getenv("FLASK_DEBUG", "false").lower() == "true"

    DATABASE_PATH: Path = Path(
        os.getenv("DATABASE_PATH", str(BASE_DIR / "database" / "smart_city_audio.db"))
    )
    MODEL_PATH: Path = Path(
        os.getenv("MODEL_PATH", str(BASE_DIR / "saved_models" / "cnn_urbansound8k.keras"))
    )
    CLASS_MAPPING_PATH: Path = Path(
        os.getenv("CLASS_MAPPING_PATH", str(BASE_DIR / "saved_models" / "class_mapping.json"))
    )
    MODEL_METADATA_PATH: Path = Path(
        os.getenv("MODEL_METADATA_PATH", str(BASE_DIR / "saved_models" / "model_metadata.json"))
    )
    EVALUATION_RESULTS_DIR: Path = Path(
        os.getenv("EVALUATION_RESULTS_DIR", str(BASE_DIR / "evaluation_results"))
    )

    CORS_ORIGINS: str = os.getenv("CORS_ORIGINS", "*")
    MAX_CONTENT_LENGTH: int = int(os.getenv("MAX_UPLOAD_MB", "20")) * 1024 * 1024
    ALLOWED_UPLOAD_EXTENSIONS = {".wav", ".mp3"}
    ALLOWED_LIVE_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac"}

    # Alert thresholds (0.0 - 1.0)
    ALERT_HIGH_THRESHOLD: float = float(os.getenv("ALERT_HIGH_THRESHOLD", "0.65"))
    ALERT_MEDIUM_THRESHOLD: float = float(os.getenv("ALERT_MEDIUM_THRESHOLD", "0.60"))
    ALERT_LOW_THRESHOLD: float = float(os.getenv("ALERT_LOW_THRESHOLD", "0.55"))
    ALERT_TEMPORAL_CONFIRMATIONS: int = int(os.getenv("ALERT_TEMPORAL_CONFIRMATIONS", "2"))
