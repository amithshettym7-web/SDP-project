"""SQLite database initialization and persistence operations."""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional


class DatabaseService:
    """Thread-safe SQLite storage for classification history and alert history."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self.init_db()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create required tables and indexes if they do not already exist."""
        with self._lock, self._connection() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS classification_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    predicted_class TEXT NOT NULL,
                    class_key TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    probabilities_json TEXT NOT NULL,
                    audio_duration REAL NOT NULL,
                    input_type TEXT NOT NULL,
                    source_name TEXT,
                    alert_severity TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alert_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    classification_id INTEGER,
                    alert_type TEXT NOT NULL,
                    sound_category TEXT NOT NULL,
                    class_key TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    alert_severity TEXT NOT NULL,
                    input_type TEXT NOT NULL,
                    message TEXT NOT NULL,
                    acknowledged INTEGER NOT NULL DEFAULT 0,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (classification_id) REFERENCES classification_history(id) ON DELETE SET NULL
                );

                CREATE INDEX IF NOT EXISTS idx_classification_timestamp
                    ON classification_history(timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_classification_class_key
                    ON classification_history(class_key);
                CREATE INDEX IF NOT EXISTS idx_alert_timestamp
                    ON alert_history(timestamp DESC);
                CREATE INDEX IF NOT EXISTS idx_alert_severity
                    ON alert_history(alert_severity);
                """
            )

    def insert_classification(
        self,
        predicted_class: str,
        class_key: str,
        confidence: float,
        probabilities: List[Dict[str, Any]],
        audio_duration: float,
        input_type: str,
        source_name: str,
        alert_severity: str,
        timestamp: str,
    ) -> int:
        """Insert a classification record and return its row ID."""
        with self._lock, self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO classification_history (
                    predicted_class, class_key, confidence, probabilities_json,
                    audio_duration, input_type, source_name, alert_severity, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    predicted_class,
                    class_key,
                    round(float(confidence), 2),
                    json.dumps(probabilities),
                    round(float(audio_duration), 3),
                    input_type,
                    source_name,
                    alert_severity,
                    timestamp,
                ),
            )
            return int(cursor.lastrowid)

    def insert_alert(
        self,
        classification_id: Optional[int],
        alert_type: str,
        sound_category: str,
        class_key: str,
        confidence: float,
        alert_severity: str,
        input_type: str,
        message: str,
        timestamp: str,
    ) -> int:
        """Insert an alert record and return its row ID."""
        with self._lock, self._connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO alert_history (
                    classification_id, alert_type, sound_category, class_key,
                    confidence, alert_severity, input_type, message, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    classification_id,
                    alert_type,
                    sound_category,
                    class_key,
                    round(float(confidence), 2),
                    alert_severity,
                    input_type,
                    message,
                    timestamp,
                ),
            )
            return int(cursor.lastrowid)

    def get_history(
        self,
        limit: int = 50,
        input_type: Optional[str] = None,
        class_key: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Query recent classification records with optional filters."""
        clauses: List[str] = []
        params: List[Any] = []

        if input_type and input_type != "all":
            clauses.append("input_type = ?")
            params.append(input_type)
        if class_key and class_key != "all":
            clauses.append("class_key = ?")
            params.append(class_key)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT id, predicted_class, class_key, confidence, probabilities_json,
                   audio_duration, input_type, source_name, alert_severity, timestamp
            FROM classification_history
            {where_sql}
            ORDER BY id DESC
            LIMIT ?
        """
        params.append(max(1, min(int(limit), 500)))

        with self._lock, self._connection() as conn:
            rows = conn.execute(query, params).fetchall()

        results: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["probabilities"] = json.loads(item.pop("probabilities_json"))
            results.append(item)
        return results

    def get_alerts(
        self,
        limit: int = 100,
        severity: Optional[str] = None,
        search: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Query alert history filtered by severity or search query."""
        clauses: List[str] = []
        params: List[Any] = []

        if severity and severity.upper() != "ALL":
            clauses.append("alert_severity = ?")
            params.append(severity.upper())

        if search and search.strip():
            term = f"%{search.strip()}%"
            clauses.append(
                "(sound_category LIKE ? OR alert_type LIKE ? OR message LIKE ?)"
            )
            params.extend([term, term, term])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = f"""
            SELECT id, classification_id, alert_type, sound_category, class_key,
                   confidence, alert_severity, input_type, message, acknowledged, timestamp
            FROM alert_history
            {where_sql}
            ORDER BY id DESC
            LIMIT ?
        """
        params.append(max(1, min(int(limit), 500)))

        with self._lock, self._connection() as conn:
            rows = conn.execute(query, params).fetchall()

        return [
            {**dict(row), "acknowledged": bool(row["acknowledged"])}
            for row in rows
        ]

    def acknowledge_alert(self, alert_id: int) -> bool:
        """Mark an alert as acknowledged by an operator."""
        with self._lock, self._connection() as conn:
            cursor = conn.execute(
                "UPDATE alert_history SET acknowledged = 1 WHERE id = ?",
                (int(alert_id),),
            )
            return cursor.rowcount > 0

    def get_analytics(self) -> Dict[str, Any]:
        """Compute summary counts, distributions, confidence buckets, and activity timeline."""
        with self._lock, self._connection() as conn:
            totals_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_classifications,
                    SUM(CASE WHEN class_key = 'siren' THEN 1 ELSE 0 END) AS total_siren_detections,
                    SUM(CASE WHEN class_key = 'car_horn' THEN 1 ELSE 0 END) AS total_car_horn_detections,
                    SUM(CASE WHEN class_key NOT IN ('siren', 'car_horn') THEN 1 ELSE 0 END) AS total_environmental_detections,
                    AVG(confidence) AS avg_confidence
                FROM classification_history
                """
            ).fetchone()

            alert_totals_row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_alerts,
                    SUM(CASE WHEN alert_severity = 'HIGH' THEN 1 ELSE 0 END) AS high_alerts,
                    SUM(CASE WHEN alert_severity = 'MEDIUM' THEN 1 ELSE 0 END) AS medium_alerts,
                    SUM(CASE WHEN alert_severity = 'LOW' THEN 1 ELSE 0 END) AS low_alerts
                FROM alert_history
                """
            ).fetchone()

            class_stats_rows = conn.execute(
                """
                SELECT
                    class_key,
                    predicted_class,
                    COUNT(*) AS count,
                    ROUND(AVG(confidence), 2) AS avg_confidence,
                    ROUND(MAX(confidence), 2) AS max_confidence,
                    ROUND(MIN(confidence), 2) AS min_confidence
                FROM classification_history
                GROUP BY class_key, predicted_class
                ORDER BY count DESC
                """
            ).fetchall()

            recent_activity_rows = conn.execute(
                """
                SELECT
                    id,
                    predicted_class,
                    class_key,
                    confidence,
                    input_type,
                    alert_severity,
                    timestamp
                FROM classification_history
                ORDER BY id DESC
                LIMIT 30
                """
            ).fetchall()

            confidence_rows = conn.execute(
                "SELECT confidence FROM classification_history"
            ).fetchall()

        # Confidence distribution histogram buckets
        buckets = [
            {"range": "0-50%", "min": 0, "max": 50, "count": 0},
            {"range": "50-65%", "min": 50, "max": 65, "count": 0},
            {"range": "65-80%", "min": 65, "max": 80, "count": 0},
            {"range": "80-90%", "min": 80, "max": 90, "count": 0},
            {"range": "90-100%", "min": 90, "max": 100.01, "count": 0},
        ]
        for row in confidence_rows:
            conf = float(row["confidence"])
            for bucket in buckets:
                if bucket["min"] <= conf < bucket["max"]:
                    bucket["count"] += 1
                    break

        recent_timeline = [dict(r) for r in reversed(recent_activity_rows)]

        return {
            "summary": {
                "total_classifications": int(totals_row["total_classifications"] or 0),
                "total_siren_detections": int(totals_row["total_siren_detections"] or 0),
                "total_car_horn_detections": int(totals_row["total_car_horn_detections"] or 0),
                "total_environmental_detections": int(
                    totals_row["total_environmental_detections"] or 0
                ),
                "avg_confidence": round(float(totals_row["avg_confidence"] or 0.0), 2),
                "total_alerts": int(alert_totals_row["total_alerts"] or 0),
                "high_alerts": int(alert_totals_row["high_alerts"] or 0),
                "medium_alerts": int(alert_totals_row["medium_alerts"] or 0),
                "low_alerts": int(alert_totals_row["low_alerts"] or 0),
            },
            "class_distribution": [dict(r) for r in class_stats_rows],
            "confidence_distribution": [
                {"range": b["range"], "count": b["count"]} for b in buckets
            ],
            "recent_activity": recent_timeline,
        }
