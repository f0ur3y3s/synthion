"""
MediaPipe hand tracking with spatial analysis for music control.
"""

import cv2
import mediapipe as mp
import numpy as np
from typing import Optional, Tuple, Dict, Any
from config import MEDIAPIPE_CONFIG, LANDMARKS, VIDEO_CONFIG, SMOOTHING_CONFIG


class HandTracker:
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_draw_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            model_complexity=MEDIAPIPE_CONFIG["model_complexity"],
            min_detection_confidence=MEDIAPIPE_CONFIG["min_detection_confidence"],
            min_tracking_confidence=MEDIAPIPE_CONFIG["min_tracking_confidence"],
            max_num_hands=MEDIAPIPE_CONFIG["max_num_hands"],
        )

        # Smoothing filters
        self.position_filter = ExponentialSmoother(SMOOTHING_CONFIG["position_alpha"])
        self.distance_filter = ExponentialSmoother(SMOOTHING_CONFIG["volume_alpha"])

        # Previous frame data for stability
        self.prev_landmarks = None
        self.hand_present = False

    def process_frame(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """
        Process a single frame and extract dual hand tracking data.

        Args:
            frame: Input frame from webcam

        Returns:
            Tuple of (processed_frame, left_hand_data, right_hand_data)
            hand_data contains: landmarks, spatial_position, distance_estimate, bounding_box, hand_type
        """
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        # Draw hand landmarks on frame
        annotated_frame = frame.copy()
        left_hand_data = None
        right_hand_data = None

        if results.multi_hand_landmarks and results.multi_handedness:
            for hand_landmarks, handedness in zip(
                results.multi_hand_landmarks, results.multi_handedness
            ):
                # Get hand classification (Left/Right)
                hand_label = handedness.classification[0].label
                hand_score = handedness.classification[0].score

                # Draw landmarks and connections with different colors for each hand
                if hand_label == "Left":
                    # Blue for left hand - use simple drawing without custom styles
                    self.mp_draw.draw_landmarks(
                        annotated_frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec=self.mp_draw.DrawingSpec(
                            color=(255, 0, 0), thickness=2, circle_radius=2
                        ),
                        connection_drawing_spec=self.mp_draw.DrawingSpec(
                            color=(255, 0, 0), thickness=2
                        ),
                    )
                else:
                    # Orange for right hand - use simple drawing without custom styles
                    self.mp_draw.draw_landmarks(
                        annotated_frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        landmark_drawing_spec=self.mp_draw.DrawingSpec(
                            color=(0, 165, 255), thickness=2, circle_radius=2
                        ),
                        connection_drawing_spec=self.mp_draw.DrawingSpec(
                            color=(0, 165, 255), thickness=2
                        ),
                    )

                # Extract hand data
                hand_data = self._extract_hand_data(
                    hand_landmarks, frame.shape, hand_label, hand_score
                )

                # Assign to appropriate hand
                if hand_label == "Left":
                    left_hand_data = hand_data
                else:
                    right_hand_data = hand_data

            self.hand_present = True
        else:
            self.hand_present = False

        return annotated_frame, left_hand_data, right_hand_data

    def _extract_hand_data(
        self,
        landmarks,
        frame_shape: Tuple[int, int, int],
        hand_label: str,
        hand_score: float,
    ) -> Dict[str, Any]:
        """Extract spatial and geometric data from hand landmarks."""
        height, width = frame_shape[:2]

        # Convert landmarks to pixel coordinates
        landmark_points = []
        for landmark in landmarks.landmark:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            z = landmark.z  # Relative depth
            landmark_points.append((x, y, z))

        # Calculate spatial position (normalized 0-1)
        spatial_pos = self._calculate_spatial_position(landmark_points, width, height)

        # Estimate distance from camera
        distance_estimate = self._estimate_distance(landmark_points, width, height)

        # Calculate bounding box
        bounding_box = self._calculate_bounding_box(landmark_points)

        # Apply smoothing
        if self.prev_landmarks is not None:
            spatial_pos = self.position_filter.update(spatial_pos)
            distance_estimate = self.distance_filter.update(distance_estimate)
        else:
            self.position_filter.reset(spatial_pos)
            self.distance_filter.reset(distance_estimate)

        self.prev_landmarks = landmark_points

        return {
            "landmarks": landmark_points,
            "spatial_position": spatial_pos,
            "distance_estimate": distance_estimate,
            "bounding_box": bounding_box,
            "raw_landmarks": landmarks,
            "hand_type": hand_label,
            "hand_confidence": hand_score,
        }

    def _calculate_spatial_position(
        self, landmarks: list, width: int, height: int
    ) -> Dict[str, float]:
        """Calculate the spatial position based on palm (wrist) location."""
        # Use wrist as the primary reference point for pitch control
        wrist = landmarks[LANDMARKS["WRIST"]]

        # Normalize wrist coordinates (0-1) - this controls pitch
        x_norm = wrist[0] / width
        y_norm = wrist[1] / height

        return {
            "x": x_norm,
            "y": 1.0
            - y_norm,  # Invert Y for intuitive control (higher hand = higher pitch)
            "z": self._calculate_depth_estimate(landmarks),
        }

    def _estimate_distance(self, landmarks: list, width: int, height: int) -> float:
        """Estimate hand distance from camera using multiple cues."""
        # Method 1: Bounding box area
        x_coords = [lm[0] for lm in landmarks]
        y_coords = [lm[1] for lm in landmarks]

        bbox_width = (max(x_coords) - min(x_coords)) / width
        bbox_height = (max(y_coords) - min(y_coords)) / height
        bbox_area = bbox_width * bbox_height

        # Method 2: Thumb to pinky distance
        thumb_tip = landmarks[LANDMARKS["THUMB_TIP"]]
        pinky_tip = landmarks[LANDMARKS["PINKY_TIP"]]

        span_distance = np.sqrt(
            (thumb_tip[0] - pinky_tip[0]) ** 2 + (thumb_tip[1] - pinky_tip[1]) ** 2
        )
        span_normalized = span_distance / max(width, height)

        # Combine both methods
        distance_estimate = (bbox_area + span_normalized) / 2

        # Normalize to 0-1 range (closer = higher value)
        return min(
            1.0, max(0.0, distance_estimate * 10)
        )  # Scale factor for sensitivity

    def _calculate_depth_estimate(self, landmarks: list) -> float:
        """Calculate depth estimate from MediaPipe's z coordinates."""
        z_coords = [lm[2] for lm in landmarks]
        avg_depth = np.mean(z_coords)

        # Normalize depth (closer = higher value)
        return max(0.0, min(1.0, -avg_depth + 0.5))

    def _calculate_bounding_box(self, landmarks: list) -> Dict[str, int]:
        """Calculate bounding box around hand landmarks."""
        x_coords = [lm[0] for lm in landmarks]
        y_coords = [lm[1] for lm in landmarks]

        return {
            "x_min": min(x_coords),
            "y_min": min(y_coords),
            "x_max": max(x_coords),
            "y_max": max(y_coords),
            "width": max(x_coords) - min(x_coords),
            "height": max(y_coords) - min(y_coords),
        }

    def get_landmark_positions(
        self, hand_data: Dict[str, Any]
    ) -> Dict[str, Tuple[int, int, float]]:
        """Get specific landmark positions for gesture recognition."""
        if not hand_data or "landmarks" not in hand_data:
            return {}

        landmarks = hand_data["landmarks"]
        positions = {}

        for name, index in LANDMARKS.items():
            if index < len(landmarks):
                positions[name] = landmarks[index]

        return positions

    def is_hand_present(self) -> bool:
        """Check if a hand is currently detected."""
        return self.hand_present

    def reset_filters(self):
        """Reset smoothing filters."""
        self.position_filter.reset()
        self.distance_filter.reset()
        self.prev_landmarks = None


class ExponentialSmoother:
    """Exponential smoothing filter for stable parameter tracking."""

    def __init__(self, alpha: float = 0.7):
        self.alpha = alpha
        self.value = None

    def update(self, new_value):
        """Update filter with new value."""
        if isinstance(new_value, dict):
            if self.value is None:
                self.value = new_value.copy()
            else:
                for key in new_value:
                    self.value[key] = (
                        self.alpha * new_value[key] + (1 - self.alpha) * self.value[key]
                    )
            return self.value.copy()
        else:
            if self.value is None:
                self.value = new_value
            else:
                self.value = self.alpha * new_value + (1 - self.alpha) * self.value
            return self.value

    def reset(self, initial_value=None):
        """Reset filter."""
        self.value = initial_value
