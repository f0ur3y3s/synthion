"""
Dual-hand spatial position to audio parameter mapping system.
Handles separate mapping for left hand (chord control) and right hand (arpeggio control).
"""

import numpy as np
from typing import Dict, Tuple, Optional
from config import (
    FREQUENCY_CONFIG,
    VOLUME_CONFIG,
    CALIBRATION_CONFIG,
    GestureMode,
    ARPEGGIATOR_CONFIG,
)


class DualSpatialMapper:
    """Maps 3D positions of both hands to audio parameters with separate calibration."""

    def __init__(self):
        # Independent calibration for each hand - no cross-contamination
        self.left_calibrated = False
        self.right_calibrated = False

        # Separate spatial bounds - left hand controls frequency, right hand controls BPM independently
        self.left_calibration_data = {
            "frequency_range": (
                FREQUENCY_CONFIG["min_freq"],
                FREQUENCY_CONFIG["max_freq"],
            ),
            "volume_range": (VOLUME_CONFIG["min_volume"], VOLUME_CONFIG["max_volume"]),
            "spatial_bounds": {"x": (0.0, 1.0), "y": (0.0, 1.0), "z": (0.0, 1.0)},
        }

        self.right_calibration_data = {
            "speed_range": (
                ARPEGGIATOR_CONFIG["min_speed_bpm"],
                ARPEGGIATOR_CONFIG["max_speed_bpm"],
            ),
            "volume_range": (VOLUME_CONFIG["min_volume"], VOLUME_CONFIG["max_volume"]),
            "spatial_bounds": {"x": (0.0, 1.0), "y": (0.0, 1.0), "z": (0.0, 1.0)},
        }

        # Auto-calibration state for both hands
        self.left_calibration_frames = 0
        self.right_calibration_frames = 0

        self.left_calibration_samples = {
            "y_positions": [],
            "distances": [],
            "hand_sizes": [],
        }
        self.right_calibration_samples = {
            "y_positions": [],
            "distances": [],
            "hand_sizes": [],
        }

    def map_left_hand_parameters(
        self,
        spatial_position: Dict[str, float],
        distance_estimate: float,
        mode: GestureMode,
    ) -> Dict[str, float]:
        """
        Map left hand position to chord parameters.

        Args:
            spatial_position: Left hand position data
            distance_estimate: Distance from camera
            mode: Current chord gesture mode

        Returns:
            Dict with 'frequency', 'volume', and other chord parameters
        """
        frequency = self.map_position_to_frequency(spatial_position, mode)
        volume = self.map_distance_to_volume(distance_estimate, "left")

        return {
            "frequency": frequency,
            "volume": volume,
            "mode": mode,
            "spatial_position": spatial_position,
            "distance_estimate": distance_estimate,
        }

    def map_right_hand_parameters(
        self,
        spatial_position: Dict[str, float],
        distance_estimate: float,
        finger_count: int,
    ) -> Dict[str, float]:
        """
        Map right hand position to arpeggiator parameters.

        Args:
            spatial_position: Right hand position data
            distance_estimate: Distance from camera
            finger_count: Number of extended fingers (0-5)

        Returns:
            Dict with 'speed_bpm', 'volume_modifier', and other arpeggio parameters
        """
        speed_bpm = self.map_position_to_speed(spatial_position)
        volume_modifier = self.map_distance_to_volume(distance_estimate, "right")
        accent_strength = self.map_x_position_to_accent(spatial_position)

        return {
            "speed_bpm": speed_bpm,
            "volume_modifier": volume_modifier,
            "accent_strength": accent_strength,
            "finger_count": finger_count,
            "spatial_position": spatial_position,
            "distance_estimate": distance_estimate,
        }

    def map_position_to_frequency(
        self, spatial_position: Dict[str, float], mode: GestureMode = GestureMode.MAJOR
    ) -> float:
        """
        Map left hand Y position to frequency based on current mode.

        Args:
            spatial_position: Dict with 'x', 'y', 'z' coordinates (0-1 normalized)
            mode: Current gesture mode affecting frequency mapping

        Returns:
            Frequency in Hz
        """
        if not spatial_position or "y" not in spatial_position:
            return FREQUENCY_CONFIG["base_freq"]

        y_pos = spatial_position["y"]

        # Apply left hand calibration bounds if available
        y_min, y_max = self.left_calibration_data["spatial_bounds"]["y"]
        y_normalized = np.clip((y_pos - y_min) / (y_max - y_min), 0.0, 1.0)

        # Base frequency calculation
        freq_min, freq_max = self.left_calibration_data["frequency_range"]
        base_frequency = freq_min + (freq_max - freq_min) * y_normalized

        # Apply mode-specific modifications
        return self._apply_mode_frequency_modifier(
            base_frequency, mode, spatial_position
        )

    def map_position_to_speed(self, spatial_position: Dict[str, float]) -> float:
        """
        Map right hand Y position to arpeggiation speed.

        Args:
            spatial_position: Right hand position data

        Returns:
            Speed in BPM
        """
        if not spatial_position or "y" not in spatial_position:
            return ARPEGGIATOR_CONFIG["min_speed_bpm"]

        y_pos = spatial_position["y"]

        # Apply right hand calibration bounds
        y_min, y_max = self.right_calibration_data["spatial_bounds"]["y"]
        y_normalized = np.clip((y_pos - y_min) / (y_max - y_min), 0.0, 1.0)

        # Map to speed range
        speed_min, speed_max = self.right_calibration_data["speed_range"]
        speed_bpm = speed_min + (speed_max - speed_min) * y_normalized

        return speed_bpm

    def map_x_position_to_accent(self, spatial_position: Dict[str, float]) -> float:
        """
        Map right hand X position to accent strength.

        Args:
            spatial_position: Right hand position data

        Returns:
            Accent strength (0-1)
        """
        if not spatial_position or "x" not in spatial_position:
            return 0.5  # Neutral accent

        x_pos = spatial_position["x"]

        # Apply right hand calibration bounds
        x_min, x_max = self.right_calibration_data["spatial_bounds"]["x"]
        x_normalized = np.clip((x_pos - x_min) / (x_max - x_min), 0.0, 1.0)

        return x_normalized

    def map_distance_to_volume(self, distance_estimate: float, hand: str) -> float:
        """
        Map hand distance to volume level.

        Args:
            distance_estimate: Distance estimate (0-1, closer = higher value)
            hand: 'left' or 'right' hand

        Returns:
            Volume level (0-1)
        """
        if distance_estimate is None:
            return 0.0

        # Choose appropriate calibration data
        if hand == "left":
            vol_min, vol_max = self.left_calibration_data["volume_range"]
        else:
            vol_min, vol_max = self.right_calibration_data["volume_range"]

        # Non-linear mapping for more natural feel
        volume = self._nonlinear_volume_mapping(distance_estimate)

        # Scale to calibrated range
        scaled_volume = vol_min + (vol_max - vol_min) * volume

        # Apply minimum threshold
        if scaled_volume < VOLUME_CONFIG["threshold"]:
            return 0.0

        return np.clip(scaled_volume, 0.0, 1.0)

    def _apply_mode_frequency_modifier(
        self,
        base_frequency: float,
        mode: GestureMode,
        spatial_position: Dict[str, float],
    ) -> float:
        """Apply gesture mode-specific frequency modifications."""
        # For chord modes, we return the base frequency since harmonics are handled in audio engine
        if mode in [
            GestureMode.MAJOR,
            GestureMode.MINOR,
            GestureMode.AUGMENTED,
            GestureMode.DIMINISHED,
            GestureMode.SUSPENDED,
        ]:
            return base_frequency

        elif mode == GestureMode.MUTED:
            return 0.0

        elif mode == GestureMode.IDLE:
            return 0.0

        else:
            # Default to base frequency for any unknown modes
            return base_frequency

    def _nonlinear_volume_mapping(self, distance: float) -> float:
        """Apply non-linear mapping for more natural volume control."""
        # Exponential curve for more responsive volume changes
        if distance < VOLUME_CONFIG["mute_distance_threshold"]:
            return 0.0

        # Smooth exponential curve
        normalized_distance = np.clip(distance, 0.0, 1.0)
        return np.power(normalized_distance, 0.7)  # Slightly curved response

    def update_left_hand_calibration(
        self,
        spatial_position: Dict[str, float],
        distance_estimate: float,
        hand_size: float,
    ) -> bool:
        """Update auto-calibration for left hand."""
        if not CALIBRATION_CONFIG["auto_calibrate"] or self.left_calibrated:
            return self.left_calibrated

        # Collect calibration samples
        if spatial_position and "y" in spatial_position:
            self.left_calibration_samples["y_positions"].append(spatial_position["y"])

        if distance_estimate is not None:
            self.left_calibration_samples["distances"].append(distance_estimate)

        if hand_size is not None:
            self.left_calibration_samples["hand_sizes"].append(hand_size)

        self.left_calibration_frames += 1

        # Check if we have enough samples
        if self.left_calibration_frames >= CALIBRATION_CONFIG["calibration_frames"]:
            self._finalize_left_calibration()
            return True

        return False

    def update_right_hand_calibration(
        self,
        spatial_position: Dict[str, float],
        distance_estimate: float,
        hand_size: float,
    ) -> bool:
        """Update auto-calibration for right hand."""
        if not CALIBRATION_CONFIG["auto_calibrate"] or self.right_calibrated:
            return self.right_calibrated

        # Collect calibration samples
        if spatial_position and "y" in spatial_position:
            self.right_calibration_samples["y_positions"].append(spatial_position["y"])

        if distance_estimate is not None:
            self.right_calibration_samples["distances"].append(distance_estimate)

        if hand_size is not None:
            self.right_calibration_samples["hand_sizes"].append(hand_size)

        self.right_calibration_frames += 1

        # Check if we have enough samples
        if self.right_calibration_frames >= CALIBRATION_CONFIG["calibration_frames"]:
            self._finalize_right_calibration()
            return True

        return False

    def _finalize_left_calibration(self):
        """Finalize left hand calibration based on collected samples."""
        if not self.left_calibration_samples["y_positions"]:
            return

        # Calculate spatial bounds from observed range
        y_positions = self.left_calibration_samples["y_positions"]
        y_min, y_max = np.percentile(y_positions, [10, 90])  # Use 10-90th percentile

        # Ensure minimum range
        if y_max - y_min < 0.3:
            center = (y_min + y_max) / 2
            y_min = max(0.0, center - 0.15)
            y_max = min(1.0, center + 0.15)

        # Update left hand spatial bounds only
        self.left_calibration_data["spatial_bounds"]["y"] = (y_min, y_max)
        self.left_calibrated = True
        print(f"Left hand calibration complete: Y range ({y_min:.2f}, {y_max:.2f})")

    def _finalize_right_calibration(self):
        """Finalize right hand calibration based on collected samples."""
        if not self.right_calibration_samples["y_positions"]:
            return

        # Calculate spatial bounds from observed range
        y_positions = self.right_calibration_samples["y_positions"]
        y_min, y_max = np.percentile(y_positions, [10, 90])  # Use 10-90th percentile

        # Ensure minimum range
        if y_max - y_min < 0.3:
            center = (y_min + y_max) / 2
            y_min = max(0.0, center - 0.15)
            y_max = min(1.0, center + 0.15)

        # Update right hand spatial bounds only
        self.right_calibration_data["spatial_bounds"]["y"] = (y_min, y_max)
        self.right_calibrated = True
        print(f"Right hand calibration complete: Y range ({y_min:.2f}, {y_max:.2f})")

    def is_calibrated(self, hand: str = "both") -> bool:
        """Check if spatial mapper is calibrated."""
        if hand == "left":
            return self.left_calibrated
        elif hand == "right":
            return self.right_calibrated
        else:  # both
            return self.left_calibrated and self.right_calibrated

    def get_calibration_progress(self, hand: str = "both") -> float:
        """Get calibration progress as percentage (0-100)."""
        if hand == "left":
            if self.left_calibrated:
                return 100.0
            return (
                self.left_calibration_frames / CALIBRATION_CONFIG["calibration_frames"]
            ) * 100.0
        elif hand == "right":
            if self.right_calibrated:
                return 100.0
            return (
                self.right_calibration_frames / CALIBRATION_CONFIG["calibration_frames"]
            ) * 100.0
        else:  # both
            left_progress = self.get_calibration_progress("left")
            right_progress = self.get_calibration_progress("right")
            return (left_progress + right_progress) / 2

    def reset_calibration(self, hand: str = "both"):
        """Reset calibration data to defaults."""
        if hand in ["left", "both"]:
            self.left_calibrated = False
            self.left_calibration_frames = 0
            self.left_calibration_samples = {
                "y_positions": [],
                "distances": [],
                "hand_sizes": [],
            }

            self.left_calibration_data = {
                "frequency_range": (
                    FREQUENCY_CONFIG["min_freq"],
                    FREQUENCY_CONFIG["max_freq"],
                ),
                "volume_range": (
                    VOLUME_CONFIG["min_volume"],
                    VOLUME_CONFIG["max_volume"],
                ),
                "spatial_bounds": {"x": (0.0, 1.0), "y": (0.0, 1.0), "z": (0.0, 1.0)},
            }

        if hand in ["right", "both"]:
            self.right_calibrated = False
            self.right_calibration_frames = 0
            self.right_calibration_samples = {
                "y_positions": [],
                "distances": [],
                "hand_sizes": [],
            }

            self.right_calibration_data = {
                "speed_range": (
                    ARPEGGIATOR_CONFIG["min_speed_bpm"],
                    ARPEGGIATOR_CONFIG["max_speed_bpm"],
                ),
                "volume_range": (
                    VOLUME_CONFIG["min_volume"],
                    VOLUME_CONFIG["max_volume"],
                ),
                "spatial_bounds": {"x": (0.0, 1.0), "y": (0.0, 1.0), "z": (0.0, 1.0)},
            }

    # Legacy compatibility methods for existing code
    @property
    def calibration_data(self):
        """Legacy property for backward compatibility."""
        return self.left_calibration_data

    def map_position_to_frequency_legacy(
        self, spatial_position: Dict[str, float], mode: GestureMode = GestureMode.MAJOR
    ) -> float:
        """Legacy method for backward compatibility."""
        return self.map_position_to_frequency(spatial_position, mode)

    def map_distance_to_volume_legacy(self, distance_estimate: float) -> float:
        """Legacy method for backward compatibility."""
        return self.map_distance_to_volume(distance_estimate, "left")
