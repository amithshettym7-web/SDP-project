"""Analytics aggregation endpoint."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify

analytics_bp = Blueprint("analytics", __name__)


@analytics_bp.route("/analytics", methods=["GET"])
def get_analytics():
    """Return classification counts, distributions, confidence buckets, and recent timeline."""
    db_service = current_app.extensions["database_service"]
    data = db_service.get_analytics()
    return jsonify(data), 200
