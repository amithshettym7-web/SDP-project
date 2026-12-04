"""Classification history endpoint."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

history_bp = Blueprint("history", __name__)


@history_bp.route("/history", methods=["GET"])
def get_classification_history():
    """Return recent audio classifications stored in SQLite."""
    db_service = current_app.extensions["database_service"]
    limit = request.args.get("limit", default=50, type=int)
    input_type = request.args.get("input_type", default="all", type=str)
    class_key = request.args.get("class_key", default="all", type=str)

    records = db_service.get_history(
        limit=limit,
        input_type=input_type,
        class_key=class_key,
    )
    return jsonify({"count": len(records), "items": records}), 200
