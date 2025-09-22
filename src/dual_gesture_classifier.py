"""
Dual-hand gesture recognition system.
Separate classifiers for left hand (chord control) and right hand (arpeggiation control).
"""

import numpy as np
from typing import Dict, Tuple, Optional, List
from collections import deque
from config import LANDMARKS, GESTURE_CONFIG, GestureMode


class LeftHandClassifier:
    """Classifies left hand gestures for chord control (0-5 fingers)."""

    def __init__(self):
        # Gesture stability tracking
        self.gesture_history = deque(maxlen=GESTURE_CONFIG["gesture_stability_frames"])
        self.current_gesture = GestureMode.IDLE
        self.gesture_confidence = 0.0

    def classify_gesture(
        self, landmark_positions: Dict[str, Tuple[int, int, float]], timestamp: float
    ) -> Tuple[GestureMode, float]:
        """
        Classify left hand gesture for chord control.

        Args:
            landmark_positions: Dictionary of landmark positions
            timestamp: Current timestamp

        Returns:
            Tuple of (gesture_mode, confidence_score)
        """
        if not landmark_positions:
            self.gesture_history.append(GestureMode.IDLE)
            return self._stabilize_gesture(timestamp)

        # Classify based on finger positions
        gesture = self._detect_chord_gesture(landmark_positions)

        # Add to history for stability
        self.gesture_history.append(gesture)

        return self._stabilize_gesture(timestamp)

    def _detect_chord_gesture(
        self, positions: Dict[str, Tuple[int, int, float]]
    ) -> GestureMode:
        """Detect chord gesture from left hand finger counting."""
        try:
            wrist = positions["WRIST"]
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

        except KeyError:
            return GestureMode.IDLE

        # Check finger extension states
        finger_states = self.get_finger_states(positions)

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

        # Map finger count to chord gesture
        gesture_map = {
            0: GestureMode.MUTED,  # 0 fingers - silence
            1: GestureMode.MAJOR,  # 1 finger - major chord
            2: GestureMode.MINOR,  # 2 fingers - minor chord
            3: GestureMode.AUGMENTED,  # 3 fingers - augmented chord
            4: GestureMode.DIMINISHED,  # 4 fingers - diminished chord
            5: GestureMode.SUSPENDED,  # 5 fingers - suspended chord
        }

        return gesture_map.get(finger_count, GestureMode.IDLE)

    def get_finger_states(
        self, positions: Dict[str, Tuple[int, int, float]]
    ) -> Dict[str, bool]:
        """Determine which fingers are extended."""
        finger_states = {
            "thumb": False,
            "index": False,
            "middle": False,
            "ring": False,
            "pinky": False,
        }

        try:
            # Thumb: check if tip is farther from wrist than MCP
            thumb_tip = positions["THUMB_TIP"]
            thumb_mcp = positions["THUMB_MCP"]
            wrist = positions["WRIST"]

            thumb_tip_dist = np.sqrt(
                (thumb_tip[0] - wrist[0]) ** 2 + (thumb_tip[1] - wrist[1]) ** 2
            )
            thumb_mcp_dist = np.sqrt(
                (thumb_mcp[0] - wrist[0]) ** 2 + (thumb_mcp[1] - wrist[1]) ** 2
            )
            finger_states["thumb"] = thumb_tip_dist > thumb_mcp_dist

            # Other fingers: check if tip is above MCP
            fingers = ["index", "middle", "ring", "pinky"]
            landmarks = ["INDEX", "MIDDLE", "RING", "PINKY"]

            for finger, landmark in zip(fingers, landmarks):
                tip = positions[f"{landmark}_TIP"]
                mcp = positions[f"{landmark}_MCP"]

                # Extended if tip Y coordinate is significantly above MCP
                extension_distance = mcp[1] - tip[1]  # Y decreases upward
                finger_states[finger] = (
                    extension_distance
                    > GESTURE_CONFIG["finger_extension_threshold"] * 100
                )

        except KeyError:
            pass

        return finger_states

    def _stabilize_gesture(self, timestamp: float) -> Tuple[GestureMode, float]:
        """Apply temporal smoothing to gesture recognition."""
        if not self.gesture_history:
            return GestureMode.IDLE, 0.0

        # Find most common gesture in recent history
        gesture_counts = {}
        for gesture in self.gesture_history:
            gesture_counts[gesture] = gesture_counts.get(gesture, 0) + 1

        # Get most frequent gesture
        most_common_gesture = max(gesture_counts.items(), key=lambda x: x[1])
        gesture, count = most_common_gesture

        # Calculate confidence based on consistency
        confidence = count / len(self.gesture_history)

        # Only change gesture if confidence is high enough
        if confidence >= GESTURE_CONFIG["gesture_confidence_threshold"]:
            self.current_gesture = gesture
            self.gesture_confidence = confidence

        return self.current_gesture, self.gesture_confidence

    def get_gesture_info(self) -> Dict[str, any]:
        """Get current gesture information for debugging."""
        return {
            "current_gesture": self.current_gesture,
            "confidence": self.gesture_confidence,
            "history_length": len(self.gesture_history),
        }


class RightHandClassifier:
    """Classifies right hand gestures for arpeggiation control (0-5 fingers)."""

    def __init__(self):
        # Gesture stability tracking
        self.gesture_history = deque(maxlen=GESTURE_CONFIG["gesture_stability_frames"])
        self.current_finger_count = 0
        self.gesture_confidence = 0.0

    def classify_gesture(
        self, landmark_positions: Dict[str, Tuple[int, int, float]], timestamp: float
    ) -> Tuple[int, float]:
        """
        Classify right hand gesture for arpeggiation control.

        Args:
            landmark_positions: Dictionary of landmark positions
            timestamp: Current timestamp

        Returns:
            Tuple of (finger_count, confidence_score)
        """
        if not landmark_positions:
            self.gesture_history.append(0)
            return self._stabilize_finger_count(timestamp)

        # Count extended fingers
        finger_count = self._count_extended_fingers(landmark_positions)

        # Add to history for stability
        self.gesture_history.append(finger_count)

        return self._stabilize_finger_count(timestamp)

    def _count_extended_fingers(
        self, positions: Dict[str, Tuple[int, int, float]]
    ) -> int:
        """Count extended fingers on right hand."""
        try:
            wrist = positions["WRIST"]
            thumb_tip = positions["THUMB_TIP"]
            thumb_mcp = positions["THUMB_MCP"]

        except KeyError:
            return 0

        # Get finger states using same logic as left hand
        finger_states = self._get_finger_states(positions)

        # Count extended fingers (including thumb)
        finger_count = sum(
            [
                finger_states["index"],
                finger_states["middle"],
                finger_states["ring"],
                finger_states["pinky"],
            ]
        )

        # Add thumb if clearly extended
        if finger_states["thumb"] and thumb_tip[1] < wrist[1] - 20:
            finger_count += 1

        return min(finger_count, 5)  # Cap at 5 fingers

    def _get_finger_states(
        self, positions: Dict[str, Tuple[int, int, float]]
    ) -> Dict[str, bool]:
        """Determine which fingers are extended (same logic as left hand)."""
        finger_states = {
            "thumb": False,
            "index": False,
            "middle": False,
            "ring": False,
            "pinky": False,
        }

        try:
            # Thumb: check if tip is farther from wrist than MCP
            thumb_tip = positions["THUMB_TIP"]
            thumb_mcp = positions["THUMB_MCP"]
            wrist = positions["WRIST"]

            thumb_tip_dist = np.sqrt(
                (thumb_tip[0] - wrist[0]) ** 2 + (thumb_tip[1] - wrist[1]) ** 2
            )
            thumb_mcp_dist = np.sqrt(
                (thumb_mcp[0] - wrist[0]) ** 2 + (thumb_mcp[1] - wrist[1]) ** 2
            )
            finger_states["thumb"] = thumb_tip_dist > thumb_mcp_dist

            # Other fingers: check if tip is above MCP
            fingers = ["index", "middle", "ring", "pinky"]
            landmarks = ["INDEX", "MIDDLE", "RING", "PINKY"]

            for finger, landmark in zip(fingers, landmarks):
                tip = positions[f"{landmark}_TIP"]
                mcp = positions[f"{landmark}_MCP"]

                # Extended if tip Y coordinate is significantly above MCP
                extension_distance = mcp[1] - tip[1]  # Y decreases upward
                finger_states[finger] = (
                    extension_distance
                    > GESTURE_CONFIG["finger_extension_threshold"] * 100
                )

        except KeyError:
            pass

        return finger_states

    def _stabilize_finger_count(self, timestamp: float) -> Tuple[int, float]:
        """Apply temporal smoothing to finger counting."""
        if not self.gesture_history:
            return 0, 0.0

        # Find most common finger count in recent history
        count_frequency = {}
        for count in self.gesture_history:
            count_frequency[count] = count_frequency.get(count, 0) + 1

        # Get most frequent count
        most_common = max(count_frequency.items(), key=lambda x: x[1])
        finger_count, frequency = most_common

        # Calculate confidence based on consistency
        confidence = frequency / len(self.gesture_history)

        # Only change finger count if confidence is high enough
        if confidence >= GESTURE_CONFIG["gesture_confidence_threshold"]:
            self.current_finger_count = finger_count
            self.gesture_confidence = confidence

        return self.current_finger_count, self.gesture_confidence

    def get_finger_info(self) -> Dict[str, any]:
        """Get current finger count information for debugging."""
        return {
            "finger_count": self.current_finger_count,
            "confidence": self.gesture_confidence,
            "history_length": len(self.gesture_history),
        }


class DualGestureClassifier:
    """Combined classifier managing both left and right hand gestures."""

    def __init__(self):
        self.left_hand = LeftHandClassifier()
        self.right_hand = RightHandClassifier()

    def classify_gestures(
        self,
        left_hand_data: Optional[Dict],
        right_hand_data: Optional[Dict],
        timestamp: float,
    ) -> Tuple[GestureMode, float, int, float]:
        """
        Classify gestures for both hands.

        Args:
            left_hand_data: Left hand landmark data
            right_hand_data: Right hand landmark data
            timestamp: Current timestamp

        Returns:
            Tuple of (left_gesture, left_confidence, right_finger_count, right_confidence)
        """
        # Get left hand gesture (chord control)
        if left_hand_data:
            left_positions = self._extract_landmark_positions(left_hand_data)
            left_gesture, left_confidence = self.left_hand.classify_gesture(
                left_positions, timestamp
            )
        else:
            left_gesture, left_confidence = GestureMode.IDLE, 0.0

        # Get right hand finger count (arpeggio control)
        if right_hand_data:
            right_positions = self._extract_landmark_positions(right_hand_data)
            right_fingers, right_confidence = self.right_hand.classify_gesture(
                right_positions, timestamp
            )
        else:
            right_fingers, right_confidence = 0, 0.0

        return left_gesture, left_confidence, right_fingers, right_confidence

    def _extract_landmark_positions(
        self, hand_data: Dict
    ) -> Dict[str, Tuple[int, int, float]]:
        """Extract landmark positions from hand data."""
        if not hand_data or "landmarks" not in hand_data:
            return {}

        landmarks = hand_data["landmarks"]
        positions = {}

        for name, index in LANDMARKS.items():
            if index < len(landmarks):
                positions[name] = landmarks[index]

        return positions

    def get_debug_info(self) -> Dict[str, any]:
        """Get debug information for both hands."""
        return {
            "left_hand": self.left_hand.get_gesture_info(),
            "right_hand": self.right_hand.get_finger_info(),
        }
