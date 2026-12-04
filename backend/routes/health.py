"""Health check endpoint."""

from __future__ import annotations

from datetime import datetime, timezone

from flask import Blueprint, current_app, jsonify

health_bp = Blueprint("health", __name__)


@health_bp.route("/health", methods=["GET"])
def health_check():
    """Return service health, model availability, and database readiness."""
    model_service = current_app.extensions["model_service"]
    db_service = current_app.extensions["database_service"]

    return (
        jsonify(
            {
                "status": "ok",
                "service": "Smart City Audio Intelligence API",
                "model_loaded": model_service.is_loaded,
                "model_status": "ready" if model_service.is_loaded else "not_trained",
                "model_message": (
                    "Trained CNN model loaded and ready for inference."
                    if model_service.is_loaded
                    else model_service.load_error
                ),
                "database_path": str(db_service.db_path),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
        ),
        200,
    )
