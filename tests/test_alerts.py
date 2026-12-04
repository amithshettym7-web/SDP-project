"""Unit tests for alert threshold gating and temporal confirmation."""

from __future__ import annotations

import unittest

from backend.services.alert_service import AlertService


class TestAlertService(unittest.TestCase):
    def test_low_confidence_suppresses_alert(self):
        service = AlertService(high_threshold=0.70, temporal_confirmations=2)
        res = service.evaluate("siren", "Siren", confidence_score=0.45, input_type="upload")
        self.assertFalse(res["triggered"])
        self.assertEqual(res["severity"], "NONE")
        self.assertEqual(res["status"], "below_threshold")

    def test_live_temporal_confirmation_requires_consecutive_hits(self):
        service = AlertService(high_threshold=0.65, temporal_confirmations=2)
        first = service.evaluate("siren", "Siren", confidence_score=0.88, input_type="live_mic")
        self.assertFalse(first["triggered"])
        self.assertEqual(first["status"], "pending_confirmation")

        second = service.evaluate("siren", "Siren", confidence_score=0.90, input_type="live_mic")
        self.assertTrue(second["triggered"])
        self.assertEqual(second["severity"], "HIGH")
        self.assertEqual(second["status"], "confirmed")

    def test_silent_chunk_resets_confirmation(self):
        service = AlertService(high_threshold=0.65, temporal_confirmations=2)
        service.evaluate("siren", "Siren", confidence_score=0.88, input_type="live_mic")
        silent = service.evaluate(
            "siren", "Siren", confidence_score=0.88, input_type="live_mic", is_silent=True
        )
        self.assertEqual(silent["status"], "silent")

        after_silence = service.evaluate("siren", "Siren", confidence_score=0.88, input_type="live_mic")
        self.assertFalse(after_silence["triggered"])
        self.assertEqual(after_silence["status"], "pending_confirmation")


if __name__ == "__main__":
    unittest.main()
