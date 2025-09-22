"""
Performance monitoring and troubleshooting feedback system.
"""

import time
import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import deque
from config import GestureMode, PERFORMANCE_CONFIG


class PerformanceIssue:
    """Represents a detected performance or usability issue."""

    def __init__(
        self,
        issue_type: str,
        severity: str,
        message: str,
        suggestion: str,
        timestamp: float,
    ):
        self.issue_type = issue_type
        self.severity = severity  # 'low', 'medium', 'high'
        self.message = message
        self.suggestion = suggestion
        self.timestamp = timestamp
        self.resolved = False


class PerformanceMonitor:
    """Monitors performance and provides troubleshooting feedback."""

    def __init__(self):
        # Performance tracking
        self.fps_history = deque(maxlen=100)
        self.gesture_confidence_history = deque(maxlen=50)
        self.hand_detection_history = deque(maxlen=50)
        self.audio_callback_history = deque(maxlen=50)

        # Issue detection
        self.current_issues = []
        self.resolved_issues = []
        self.last_check_time = time.time()

        # State tracking for issue detection
        self.consecutive_low_fps = 0
        self.consecutive_no_hand = 0
        self.consecutive_low_confidence = 0
        self.last_gesture_change = time.time()
        self.last_successful_detection = time.time()

        # Thresholds
        self.low_fps_threshold = 20.0
        self.low_confidence_threshold = 0.3
        self.no_hand_timeout = 5.0  # seconds
        self.low_performance_timeout = 3.0

    def update_performance_metrics(
        self,
        fps: float,
        hand_detected: bool,
        gesture_confidence: float,
        audio_info: Dict,
    ):
        """Update performance metrics and check for issues."""
        current_time = time.time()

        # Record metrics
        self.fps_history.append(fps)
        self.hand_detection_history.append(hand_detected)
        self.gesture_confidence_history.append(gesture_confidence)

        if hand_detected:
            self.last_successful_detection = current_time
            self.consecutive_no_hand = 0
        else:
            self.consecutive_no_hand += 1

        # Check for performance issues
        if current_time - self.last_check_time > 1.0:  # Check every second
            self._check_for_issues(current_time)
            self.last_check_time = current_time

    def _check_for_issues(self, current_time: float):
        """Check for various performance and usability issues."""
        # Clear resolved issues older than 30 seconds
        self.current_issues = [
            issue
            for issue in self.current_issues
            if current_time - issue.timestamp < 30.0
        ]

        # Check FPS performance
        if len(self.fps_history) > 10:
            recent_fps = list(self.fps_history)[-10:]
            if recent_fps:  # Ensure not empty
                avg_fps = np.mean(recent_fps)
            else:
                avg_fps = 0
            if avg_fps < self.low_fps_threshold:
                self.consecutive_low_fps += 1
                if self.consecutive_low_fps > 3:
                    self._add_issue_if_new(
                        "low_fps",
                        "medium",
                        f"Low frame rate detected: {avg_fps:.1f} FPS",
                        "Try closing other programs or reducing camera resolution",
                        current_time,
                    )
            else:
                self.consecutive_low_fps = 0
                self._resolve_issue("low_fps")

        # Check hand detection
        if current_time - self.last_successful_detection > self.no_hand_timeout:
            self._add_issue_if_new(
                "no_hand_detection",
                "high",
                "Hand not detected for extended period",
                "Check lighting, remove gloves/rings, keep hand visible in frame",
                current_time,
            )
        else:
            self._resolve_issue("no_hand_detection")

        # Check gesture confidence
        if len(self.gesture_confidence_history) > 5:
            recent_confidence = list(self.gesture_confidence_history)[-5:]
            non_zero_confidence = [c for c in recent_confidence if c > 0]

            if non_zero_confidence:  # Ensure not empty
                avg_confidence = np.mean(non_zero_confidence)
            else:
                avg_confidence = 0

            if (
                len(non_zero_confidence) > 0
                and avg_confidence < self.low_confidence_threshold
            ):
                self.consecutive_low_confidence += 1
                if self.consecutive_low_confidence > 5:
                    self._add_issue_if_new(
                        "low_gesture_confidence",
                        "medium",
                        f"Poor gesture recognition: {avg_confidence:.1f} confidence",
                        "Hold gestures clearly for 2 seconds, improve lighting",
                        current_time,
                    )
            else:
                self.consecutive_low_confidence = 0
                self._resolve_issue("low_gesture_confidence")

        # Check for camera/tracking issues
        if len(self.hand_detection_history) > 10:
            recent_detection = list(self.hand_detection_history)[-20:]
            hand_detection_rate = np.mean(recent_detection) if recent_detection else 1.0
        else:
            hand_detection_rate = 1.0
        if hand_detection_rate < 0.3:  # Less than 30% detection rate
            self._add_issue_if_new(
                "poor_tracking",
                "high",
                f"Poor hand tracking: {hand_detection_rate * 100:.0f}% detection rate",
                "Improve lighting, use plain background, adjust camera angle",
                current_time,
            )
        else:
            self._resolve_issue("poor_tracking")

    def _add_issue_if_new(
        self,
        issue_type: str,
        severity: str,
        message: str,
        suggestion: str,
        timestamp: float,
    ):
        """Add issue if not already present."""
        # Check if this issue type already exists
        existing = [
            issue for issue in self.current_issues if issue.issue_type == issue_type
        ]
        if not existing:
            issue = PerformanceIssue(
                issue_type, severity, message, suggestion, timestamp
            )
            self.current_issues.append(issue)

    def _resolve_issue(self, issue_type: str):
        """Mark issue as resolved."""
        for issue in self.current_issues:
            if issue.issue_type == issue_type:
                issue.resolved = True
                self.resolved_issues.append(issue)
                self.current_issues.remove(issue)
                break

    def get_current_issues(self) -> List[PerformanceIssue]:
        """Get list of current unresolved issues."""
        return [issue for issue in self.current_issues if not issue.resolved]

    def get_high_priority_issues(self) -> List[PerformanceIssue]:
        """Get high priority issues that need immediate attention."""
        return [
            issue
            for issue in self.current_issues
            if issue.severity == "high" and not issue.resolved
        ]

    def get_performance_summary(self) -> Dict:
        """Get overall performance summary."""
        current_time = time.time()

        # Calculate averages safely
        avg_fps = np.mean(list(self.fps_history)) if len(self.fps_history) > 0 else 0
        detection_rate = (
            np.mean(list(self.hand_detection_history))
            if len(self.hand_detection_history) > 0
            else 0
        )

        # Handle gesture confidence safely
        non_zero_confidence = [c for c in self.gesture_confidence_history if c > 0]
        avg_confidence = (
            np.mean(non_zero_confidence) if len(non_zero_confidence) > 0 else 0
        )

        # Determine overall health
        health_score = 100
        if avg_fps < self.low_fps_threshold:
            health_score -= 30
        if detection_rate < 0.5:
            health_score -= 40
        if avg_confidence < 0.5:
            health_score -= 20
        if current_time - self.last_successful_detection > self.no_hand_timeout:
            health_score -= 50

        health_score = max(0, health_score)

        # Determine status
        if health_score >= 80:
            status = "excellent"
        elif health_score >= 60:
            status = "good"
        elif health_score >= 40:
            status = "fair"
        else:
            status = "poor"

        return {
            "health_score": health_score,
            "status": status,
            "avg_fps": avg_fps,
            "detection_rate": detection_rate * 100,
            "avg_confidence": avg_confidence,
            "time_since_last_detection": current_time - self.last_successful_detection,
            "active_issues": len(self.get_current_issues()),
            "high_priority_issues": len(self.get_high_priority_issues()),
        }

    def get_recommendations(self) -> List[str]:
        """Get personalized recommendations based on detected issues."""
        recommendations = []
        current_issues = self.get_current_issues()

        if not current_issues:
            recommendations.append(
                "✅ System running well! Keep up the good hand movements!"
            )
            return recommendations

        # Group recommendations by category
        lighting_issues = [
            i for i in current_issues if "lighting" in i.suggestion.lower()
        ]
        performance_issues = [
            i
            for i in current_issues
            if "fps" in i.issue_type or "performance" in i.issue_type
        ]
        tracking_issues = [
            i
            for i in current_issues
            if "tracking" in i.issue_type or "detection" in i.issue_type
        ]

        if lighting_issues:
            recommendations.append(
                "💡 Improve lighting: Face a window or bright light source"
            )

        if tracking_issues:
            recommendations.append(
                "👁️ Improve tracking: Remove rings/gloves, use plain background"
            )

        if performance_issues:
            recommendations.append(
                "⚡ Boost performance: Close other programs, restart app if needed"
            )

        # Add specific high-priority suggestions
        for issue in self.get_high_priority_issues():
            if issue.suggestion not in [r.split(": ", 1)[-1] for r in recommendations]:
                recommendations.append(f"🚨 {issue.suggestion}")

        return recommendations[:4]  # Limit to 4 recommendations

    def reset_monitoring(self):
        """Reset all monitoring data."""
        self.fps_history.clear()
        self.gesture_confidence_history.clear()
        self.hand_detection_history.clear()
        self.audio_callback_history.clear()
        self.current_issues = []
        self.resolved_issues = []
        self.consecutive_low_fps = 0
        self.consecutive_no_hand = 0
        self.consecutive_low_confidence = 0
        self.last_successful_detection = time.time()

    def dismiss_issue(self, issue_type: str):
        """Manually dismiss an issue."""
        self._resolve_issue(issue_type)
