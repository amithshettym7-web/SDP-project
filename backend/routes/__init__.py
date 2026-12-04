"""API blueprint registration for the Smart City Audio Intelligence backend."""

from __future__ import annotations

from flask import Flask

from backend.routes.alerts import alerts_bp
from backend.routes.analytics import analytics_bp
from backend.routes.health import health_bp
from backend.routes.history import history_bp
from backend.routes.model_info import model_info_bp
from backend.routes.predict import predict_bp


def register_blueprints(app: Flask) -> None:
    """Attach all REST API blueprints under /api."""
    app.register_blueprint(health_bp, url_prefix="/api")
    app.register_blueprint(predict_bp, url_prefix="/api")
    app.register_blueprint(history_bp, url_prefix="/api")
    app.register_blueprint(analytics_bp, url_prefix="/api")
    app.register_blueprint(alerts_bp, url_prefix="/api")
    app.register_blueprint(model_info_bp, url_prefix="/api")
