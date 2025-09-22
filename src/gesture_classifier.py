"""
Hybrid gesture recognition system for hand pose classification.
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
from collections import deque
from config import LANDMARKS, GESTURE_CONFIG, GestureMode


class GestureClassifier:
    """Classifies hand gestures from MediaPipe landmarks using hybrid approach."""

    def __init__(self):
        # Gesture stability tracking
        self.gesture_history = deque(maxlen=GESTURE_CONFIG["gesture_stability_frames"])
        self.current_gesture = GestureMode.IDLE
        self.gesture_confidence = 0.0

        # Remove octave mode timing (no longer needed)
        pass

    def classify_gesture(
        self, landmark_positions: Dict[str, Tuple[int, int, float]], timestamp: float
    ) -> Tuple[GestureMode, float]:
        """
        Classify current hand gesture from landmark positions.

        Args:
            landmark_positions: Dictionary of landmark positions
            timestamp: Current timestamp for octave mode timing

        Returns:
            Tuple of (gesture_mode, confidence_score)
        """
        if not landmark_positions:
            self.gesture_history.append(GestureMode.IDLE)
            return self._stabilize_gesture(timestamp)

        # Classify based on finger positions
        gesture = self._detect_gesture_from_landmarks(landmark_positions)

        # Add to history for stability
        self.gesture_history.append(gesture)

        return self._stabilize_gesture(timestamp)

    def _detect_gesture_from_landmarks(
        self, positions: Dict[str, Tuple[int, int, float]]
    ) -> GestureMode:
        """Detect gesture from landmark positions using finger extension analysis."""

        # Extract required landmarks
        try:
            thumb_tip = positions["THUMB_TIP"]
            thumb_mcp = positions["THUMB_MCP"]
            index_tip = positions["INDEX_TIP"]
            index_mcp = positions["INDEX_MCP"]
            middle_tip = positions["MIDDLE_TIP"]
            middle_mcp = positions["MIDDLE_MCP"]
            ring_tip = positions["RING_TIP"]
            ring_mcp = positions["RING_MCP"]
            pinky_tip = positions["PINKY_TIP"]
            pinky_mcp = positions["PINKY_MCP"]
            wrist = positions["WRIST"]
        except KeyError:
            return GestureMode.IDLE

        # Analyze finger extensions
        finger_states = self._analyze_finger_extensions(positions)

        # Count extended fingers (excluding thumb for consistency)
        finger_count = sum(
            [
                finger_states["index"],
                finger_states["middle"],
                finger_states["ring"],
                finger_states["pinky"],
            ]
        )

        # Add thumb if it's clearly extended upward
        if finger_states["thumb"] and thumb_tip[1] < wrist[1] - 20:
            finger_count += 1

        # Map finger count to chord qualities
        if finger_count == 0:
            return GestureMode.MUTED  # No fingers - silence
        elif finger_count == 1:
            return GestureMode.MAJOR  # 1 finger - major chord
        elif finger_count == 2:
            return GestureMode.MINOR  # 2 fingers - minor chord
        elif finger_count == 3:
            return GestureMode.AUGMENTED  # 3 fingers - augmented chord
        elif finger_count == 4:
            return GestureMode.DIMINISHED  # 4 fingers - diminished chord
        elif finger_count >= 5:
            return GestureMode.SUSPENDED  # 5 fingers - suspended chord
        else:
            return GestureMode.IDLE

    def _analyze_finger_extensions(
        self, positions: Dict[str, Tuple[int, int, float]]
    ) -> Dict[str, bool]:
        """Analyze which fingers are extended based on tip vs MCP positions."""

        finger_states = {
            "thumb": False,
            "index": False,
            "middle": False,
            "ring": False,
            "pinky": False,
        }

        # Use pixel-based distance threshold (more reliable)
        pixel_threshold = 20  # pixels

        # Simpler approach: use direct tip-to-MCP comparison in Y direction
        # This is more reliable for typical hand orientations

        # Thumb extension (check horizontal distance)
        thumb_tip = positions["THUMB_TIP"]
        thumb_mcp = positions["THUMB_MCP"]
        wrist = positions["WRIST"]

        # Thumb is extended if it's significantly away from the hand center
        thumb_distance = self._calculate_2d_distance(thumb_tip, wrist)
        finger_states["thumb"] = thumb_distance > 60  # Simple pixel threshold

        # Other fingers - check if tip is above MCP (for typical hand orientation)
        finger_pairs = [
            ("index", "INDEX_TIP", "INDEX_MCP"),
            ("middle", "MIDDLE_TIP", "MIDDLE_MCP"),
            ("ring", "RING_TIP", "RING_MCP"),
            ("pinky", "PINKY_TIP", "PINKY_MCP"),
        ]

        for finger_name, tip_key, mcp_key in finger_pairs:
            tip = positions[tip_key]
            mcp = positions[mcp_key]

            # Simple check: tip should be significantly above MCP when extended
            # Also check that tip is farther from wrist than MCP
            tip_to_wrist = self._calculate_2d_distance(tip, wrist)
            mcp_to_wrist = self._calculate_2d_distance(mcp, wrist)

            # Extended if tip is farther from wrist AND above MCP
            is_extended = (tip_to_wrist > mcp_to_wrist + 15) and (tip[1] < mcp[1] + 10)
            finger_states[finger_name] = is_extended

        return finger_states

    def _calculate_distance(
        self, point1: Tuple[int, int, float], point2: Tuple[int, int, float]
    ) -> float:
        """Calculate Euclidean distance between two 3D points."""
        return np.sqrt(
            (point1[0] - point2[0]) ** 2
            + (point1[1] - point2[1]) ** 2
            + (point1[2] - point2[2]) ** 2
        )

    def _calculate_2d_distance(
        self, point1: Tuple[int, int, float], point2: Tuple[int, int, float]
    ) -> float:
        """Calculate 2D pixel distance between two points (ignoring Z)."""
        return np.sqrt((point1[0] - point2[0]) ** 2 + (point1[1] - point2[1]) ** 2)

    def _stabilize_gesture(self, timestamp: float) -> Tuple[GestureMode, float]:
        """Apply temporal stability to gesture detection."""
        if not self.gesture_history:
            return GestureMode.IDLE, 0.0

        # No special timing handling needed for chord modes

        # Count occurrences of each gesture in recent history
        gesture_counts = {}
        for gesture in self.gesture_history:
            gesture_counts[gesture] = gesture_counts.get(gesture, 0) + 1

        # Find most frequent gesture
        most_frequent = max(gesture_counts.items(), key=lambda x: x[1])
        dominant_gesture, count = most_frequent

        # Calculate confidence based on consistency
        confidence = count / len(self.gesture_history)

        # Only change gesture if confidence is high enough
        if confidence >= GESTURE_CONFIG["gesture_confidence_threshold"]:
            self.current_gesture = dominant_gesture
            self.gesture_confidence = confidence

        return self.current_gesture, self.gesture_confidence

    def get_gesture_info(self) -> Dict[str, any]:
        """Get detailed information about current gesture state."""
        return {
            "current_gesture": self.current_gesture,
            "confidence": self.gesture_confidence,
            "history_length": len(self.gesture_history),
            "finger_count": self._get_current_finger_count(),
        }

    def _get_current_finger_count(self) -> int:
        """Get the current finger count for debugging."""
        # This would need the current landmark positions to calculate
        # For now, return estimated count based on gesture mode
        mode_to_count = {
            GestureMode.MUTED: 0,
            GestureMode.MAJOR: 1,
            GestureMode.MINOR: 2,
            GestureMode.AUGMENTED: 3,
            GestureMode.DIMINISHED: 4,
            GestureMode.SUSPENDED: 5,
            GestureMode.IDLE: 0,
        }
        return mode_to_count.get(self.current_gesture, 0)

    def reset(self):
        """Reset gesture classifier state."""
        self.gesture_history.clear()
        self.current_gesture = GestureMode.IDLE
        self.gesture_confidence = 0.0

    def force_gesture(self, gesture: GestureMode, timestamp: float = None):
        """Force a specific gesture mode (useful for testing/debugging)."""
        self.current_gesture = gesture
        self.gesture_confidence = 1.0
        self.gesture_history.clear()
        self.gesture_history.append(gesture)

    def is_gesture_stable(self) -> bool:
        """Check if current gesture detection is stable."""
        return self.gesture_confidence >= GESTURE_CONFIG["gesture_confidence_threshold"]

    def get_finger_states(
        self, landmark_positions: Dict[str, Tuple[int, int, float]]
    ) -> Dict[str, bool]:
        """Get current finger extension states for debugging."""
        if not landmark_positions:
            return {
                "thumb": False,
                "index": False,
                "middle": False,
                "ring": False,
                "pinky": False,
            }

        return self._analyze_finger_extensions(landmark_positions)
