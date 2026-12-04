"""Alert history and threshold configuration endpoints."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify, request

alerts_bp = Blueprint("alerts", __name__)


@alerts_bp.route("/alerts", methods=["GET"])
def list_alerts():
    """List AI-detected sound alerts with optional severity and search filters."""
    db_service = current_app.extensions["database_service"]
    limit = request.args.get("limit", default=100, type=int)
    severity = request.args.get("severity", default="ALL", type=str)
    search = request.args.get("search", default="", type=str)

    items = db_service.get_alerts(limit=limit, severity=severity, search=search)
    return jsonify({"count": len(items), "items": items}), 200


@alerts_bp.route("/alerts/<int:alert_id>/acknowledge", methods=["PATCH"])
def acknowledge_alert(alert_id: int):
    """Mark an alert as acknowledged."""
    db_service = current_app.extensions["database_service"]
    updated = db_service.acknowledge_alert(alert_id)
    if not updated:
        return jsonify({"error": f"Alert {alert_id} not found."}), 404
    return jsonify({"id": alert_id, "acknowledged": True}), 200


@alerts_bp.route("/alerts/reset-buffer", methods=["POST"])
def reset_temporal_buffer():
    """Reset the live-monitoring temporal confirmation sliding window."""
    alert_service = current_app.extensions["alert_service"]
    alert_service.reset_temporal_buffer()
    return jsonify({"status": "reset"}), 200


@alerts_bp.route("/alert-config", methods=["GET", "PUT"])
def alert_config():
    """Get or update alert confidence thresholds and temporal confirmation window."""
    alert_service = current_app.extensions["alert_service"]
    if request.method == "GET":
        return jsonify(alert_service.get_config()), 200

    payload = request.get_json(silent=True) or {}
    try:
        updated = alert_service.update_config(
            high_threshold=payload.get("high_threshold"),
            medium_threshold=payload.get("medium_threshold"),
            low_threshold=payload.get("low_threshold"),
            temporal_confirmations=payload.get("temporal_confirmations"),
        )
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"Invalid alert configuration: {exc}"}), 400

    return jsonify(updated), 200
