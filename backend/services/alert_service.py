"""Intelligent alert evaluation with configurable thresholds and temporal confirmation.

All alerts are explicitly framed as AI-detected sound events requiring human
verification, never as confirmed real-world emergencies or accidents.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional


@dataclass(frozen=True)
class AlertRule:
    severity: str
    alert_type: str
    message: str


ALERT_RULES: Dict[str, AlertRule] = {
    "siren": AlertRule(
        severity="HIGH",
        alert_type="AI-Detected Siren Sound",
        message=(
            "AI detected a siren-like acoustic pattern. Verify context before action; "
            "this is an audio classification event, not a confirmed emergency."
        ),
    ),
    "car_horn": AlertRule(
        severity="MEDIUM",
        alert_type="AI-Detected Traffic Horn",
        message="AI detected car horn activity indicating potential traffic congestion.",
    ),
    "engine_idling": AlertRule(
        severity="LOW",
        alert_type="AI-Detected Engine Idling",
        message="AI detected idling engine sound in the monitored road zone.",
    ),
    "jackhammer": AlertRule(
        severity="LOW",
        alert_type="AI-Detected Construction Activity",
        message="AI detected jackhammer construction noise.",
    ),
    "drilling": AlertRule(
        severity="LOW",
        alert_type="AI-Detected Construction Activity",
        message="AI detected drilling noise in the monitored zone.",
    ),
    "gun_shot": AlertRule(
        severity="LOW",
        alert_type="AI-Detected Impulse Noise",
        message="AI detected a sharp impulse sound matching the gun_shot class (requires verification).",
    ),
    "air_conditioner": AlertRule(
        severity="LOW",
        alert_type="AI-Detected Environmental Sound",
        message="AI detected ambient air conditioner hum.",
    ),
    "children_playing": AlertRule(
        severity="LOW",
        alert_type="AI-Detected Environmental Sound",
        message="AI detected ambient voices / children playing.",
    ),
    "dog_bark": AlertRule(
        severity="LOW",
        alert_type="AI-Detected Environmental Sound",
        message="AI detected dog barking in the monitored area.",
    ),
    "street_music": AlertRule(
        severity="LOW",
        alert_type="AI-Detected Environmental Sound",
        message="AI detected street music / ambient audio.",
    ),
}


class AlertService:
    """Evaluates classification results against confidence thresholds and temporal stability."""

    def __init__(
        self,
        high_threshold: float = 0.65,
        medium_threshold: float = 0.60,
        low_threshold: float = 0.55,
        temporal_confirmations: int = 2,
    ) -> None:
        self._lock = threading.Lock()
        self.high_threshold = float(high_threshold)
        self.medium_threshold = float(medium_threshold)
        self.low_threshold = float(low_threshold)
        self.temporal_confirmations = max(1, int(temporal_confirmations))
        self._recent_live_classes: Deque[str] = deque(maxlen=max(5, self.temporal_confirmations * 2))

    def get_config(self) -> Dict[str, object]:
        with self._lock:
            return {
                "high_threshold": self.high_threshold,
                "medium_threshold": self.medium_threshold,
                "low_threshold": self.low_threshold,
                "temporal_confirmations": self.temporal_confirmations,
            }

    def update_config(
        self,
        high_threshold: Optional[float] = None,
        medium_threshold: Optional[float] = None,
        low_threshold: Optional[float] = None,
        temporal_confirmations: Optional[int] = None,
    ) -> Dict[str, object]:
        with self._lock:
            if high_threshold is not None:
                self.high_threshold = min(0.99, max(0.1, float(high_threshold)))
            if medium_threshold is not None:
                self.medium_threshold = min(0.99, max(0.1, float(medium_threshold)))
            if low_threshold is not None:
                self.low_threshold = min(0.99, max(0.1, float(low_threshold)))
            if temporal_confirmations is not None:
                self.temporal_confirmations = max(1, min(10, int(temporal_confirmations)))
                self._recent_live_classes = deque(
                    list(self._recent_live_classes)[-self.temporal_confirmations :],
                    maxlen=max(5, self.temporal_confirmations * 2),
                )
        return self.get_config()

    def reset_temporal_buffer(self) -> None:
        with self._lock:
            self._recent_live_classes.clear()

    def _threshold_for_severity(self, severity: str) -> float:
        if severity == "HIGH":
            return self.high_threshold
        if severity == "MEDIUM":
            return self.medium_threshold
        return self.low_threshold

    def evaluate(
        self,
        class_key: str,
        predicted_label: str,
        confidence_score: float,
        input_type: str,
        is_silent: bool = False,
    ) -> Dict[str, object]:
        """Determine whether a prediction should generate an alert."""
        if is_silent:
            with self._lock:
                if input_type == "live_mic":
                    self._recent_live_classes.append("silence")
            return {
                "triggered": False,
                "severity": "NONE",
                "alert_type": None,
                "sound_category": predicted_label,
                "message": "Ambient audio below RMS threshold; alert suppressed.",
                "status": "silent",
                "confirmations": 0,
                "required_confirmations": self.temporal_confirmations,
            }

        rule = ALERT_RULES.get(
            class_key,
            AlertRule(
                severity="LOW",
                alert_type="AI-Detected Environmental Sound",
                message=f"AI detected '{predicted_label}' sound event.",
            ),
        )

        with self._lock:
            threshold = self._threshold_for_severity(rule.severity)
            if confidence_score < threshold:
                if input_type == "live_mic":
                    self._recent_live_classes.append("uncertain")
                return {
                    "triggered": False,
                    "severity": "NONE",
                    "alert_type": rule.alert_type,
                    "sound_category": predicted_label,
                    "message": (
                        f"Confidence {confidence_score * 100:.1f}% is below "
                        f"{threshold * 100:.0f}% threshold for {rule.severity} alert."
                    ),
                    "status": "below_threshold",
                    "confirmations": 0,
                    "required_confirmations": self.temporal_confirmations,
                }

            # Temporal confirmation for live microphone chunks prevents single-frame false positives
            if input_type == "live_mic" and rule.severity in {"HIGH", "MEDIUM"}:
                self._recent_live_classes.append(class_key)
                recent_tail = list(self._recent_live_classes)[-self.temporal_confirmations :]
                consecutive_matches = 0
                for item in reversed(recent_tail):
                    if item == class_key:
                        consecutive_matches += 1
                    else:
                        break

                if consecutive_matches < self.temporal_confirmations:
                    return {
                        "triggered": False,
                        "severity": rule.severity,
                        "alert_type": rule.alert_type,
                        "sound_category": predicted_label,
                        "message": (
                            f"Pending temporal confirmation ({consecutive_matches}/"
                            f"{self.temporal_confirmations}) for {predicted_label}."
                        ),
                        "status": "pending_confirmation",
                        "confirmations": consecutive_matches,
                        "required_confirmations": self.temporal_confirmations,
                    }

                return {
                    "triggered": True,
                    "severity": rule.severity,
                    "alert_type": rule.alert_type,
                    "sound_category": predicted_label,
                    "message": rule.message,
                    "status": "confirmed",
                    "confirmations": consecutive_matches,
                    "required_confirmations": self.temporal_confirmations,
                }

            if input_type == "live_mic":
                self._recent_live_classes.append(class_key)

            return {
                "triggered": True,
                "severity": rule.severity,
                "alert_type": rule.alert_type,
                "sound_category": predicted_label,
                "message": rule.message,
                "status": "confirmed",
                "confirmations": 1,
                "required_confirmations": 1,
            }
