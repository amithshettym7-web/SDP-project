"""Flask application factory and development server entrypoint.

Run from the repository root:
    python -m backend.app
"""

from __future__ import annotations

from typing import Optional

from flask import Flask, jsonify
from flask_cors import CORS

from backend.config import Config
from backend.routes import register_blueprints
from backend.services.alert_service import AlertService
from backend.services.database_service import DatabaseService
from backend.services.model_service import ModelService


def create_app(config_override: Optional[type] = None) -> Flask:
    """Create and configure the Flask application instance."""
    cfg = config_override or Config

    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = cfg.MAX_CONTENT_LENGTH
    app.config["APP_CONFIG"] = cfg

    origins = (
        "*"
        if cfg.CORS_ORIGINS.strip() == "*"
        else [o.strip() for o in cfg.CORS_ORIGINS.split(",") if o.strip()]
    )
    CORS(app, resources={r"/api/*": {"origins": origins}})

    # Initialize singleton services (never trains on server startup)
    db_service = DatabaseService(db_path=cfg.DATABASE_PATH)
    alert_service = AlertService(
        high_threshold=cfg.ALERT_HIGH_THRESHOLD,
        medium_threshold=cfg.ALERT_MEDIUM_THRESHOLD,
        low_threshold=cfg.ALERT_LOW_THRESHOLD,
        temporal_confirmations=cfg.ALERT_TEMPORAL_CONFIRMATIONS,
    )
    model_service = ModelService(
        model_path=cfg.MODEL_PATH,
        class_mapping_path=cfg.CLASS_MAPPING_PATH,
        model_metadata_path=cfg.MODEL_METADATA_PATH,
    )

    app.extensions["database_service"] = db_service
    app.extensions["alert_service"] = alert_service
    app.extensions["model_service"] = model_service

    register_blueprints(app)

    @app.errorhandler(413)
    def handle_file_too_large(_err):
        max_mb = cfg.MAX_CONTENT_LENGTH / (1024 * 1024)
        return (
            jsonify(
                {
                    "error": f"Uploaded file exceeds maximum allowed size of {max_mb:.1f} MB.",
                    "code": "FILE_TOO_LARGE",
                }
            ),
            413,
        )

    @app.route("/", methods=["GET"])
    def root_index():
        return (
            jsonify(
                {
                    "name": "Smart City Audio Intelligence API",
                    "health": "/api/health",
                    "docs": "See README.md for REST API endpoints.",
                }
            ),
            200,
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)
