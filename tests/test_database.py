"""Unit tests for SQLite database initialization, CRUD, and analytics."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from backend.services.database_service import DatabaseService


class TestDatabaseService(unittest.TestCase):
    def test_classification_and_alert_persistence(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            db = DatabaseService(Path(tmp_dir) / "test.db")
            cid = db.insert_classification(
                predicted_class="Siren",
                class_key="siren",
                confidence=91.5,
                probabilities=[{"key": "siren", "label": "Siren", "probability": 0.915, "percentage": 91.5}],
                audio_duration=3.2,
                input_type="upload",
                source_name="sample.wav",
                alert_severity="HIGH",
                timestamp="2026-11-29T12:00:00+00:00",
            )
            self.assertGreater(cid, 0)

            aid = db.insert_alert(
                classification_id=cid,
                alert_type="AI-Detected Siren Sound",
                sound_category="Siren",
                class_key="siren",
                confidence=91.5,
                alert_severity="HIGH",
                input_type="upload",
                message="AI detected siren-like pattern.",
                timestamp="2026-11-29T12:00:00+00:00",
            )
            self.assertGreater(aid, 0)

            history = db.get_history(limit=10)
            self.assertEqual(len(history), 1)
            self.assertEqual(history[0]["predicted_class"], "Siren")

            alerts = db.get_alerts(severity="HIGH")
            self.assertEqual(len(alerts), 1)
            self.assertFalse(alerts[0]["acknowledged"])

            self.assertTrue(db.acknowledge_alert(aid))
            self.assertTrue(db.get_alerts(severity="HIGH")[0]["acknowledged"])

            analytics = db.get_analytics()
            self.assertEqual(analytics["summary"]["total_classifications"], 1)
            self.assertEqual(analytics["summary"]["total_siren_detections"], 1)
            self.assertEqual(analytics["summary"]["high_alerts"], 1)


if __name__ == "__main__":
    unittest.main()
