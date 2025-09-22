"""
Arpeggiator engine for right-hand pattern control.
Handles arpeggiation patterns, timing, and note sequencing.
"""

import time
import numpy as np
from typing import Dict, List, Optional, Tuple
from config import ARPEGGIATOR_CONFIG, CHORD_CONFIG, GestureMode


class Arpeggiator:
    """Arpeggiator engine for generating sequential note patterns."""

    def __init__(self):
        # Current arpeggiator state
        self.current_pattern = ARPEGGIATOR_CONFIG["default_pattern"]
        self.current_bpm = 120  # Default BPM
        self.current_chord_type = "major"
        self.current_base_frequency = 440.0

        # Pattern sequencing
        self.pattern_position = 0
        self.last_note_time = 0.0
        self.note_interval = 60.0 / (self.current_bpm * 4)  # 16th notes

        # Audio generation state
        self.active_note_index = 0
        self.is_playing = False

    def update_parameters(
        self,
        finger_count: int,
        hand_position: Dict[str, float],
        chord_type: str,
        base_frequency: float,
    ) -> Dict[str, any]:
        """
        Update arpeggiator parameters based on right-hand gesture and position.

        Args:
            finger_count: Number of extended fingers (0-5)
            hand_position: Right hand spatial position
            chord_type: Current chord type from left hand
            base_frequency: Base frequency from left hand

        Returns:
            Dict with current arpeggiator state
        """
        # Map finger count to arpeggio pattern
        pattern_map = {
            0: "none",  # Full chord
            1: "up",  # Up arpeggio
            2: "down",  # Down arpeggio
            3: "up_down",  # Up-down arpeggio
            4: "broken",  # Broken chord
            5: "complex",  # Complex pattern
        }

        self.current_pattern = pattern_map.get(finger_count, "none")
        self.current_chord_type = chord_type
        self.current_base_frequency = base_frequency

        # Map hand height to BPM (higher hand = faster)
        if hand_position and "y" in hand_position:
            y_pos = hand_position["y"]  # 0-1 normalized
            min_bpm = ARPEGGIATOR_CONFIG["min_speed_bpm"]
            max_bpm = ARPEGGIATOR_CONFIG["max_speed_bpm"]
            self.current_bpm = min_bpm + (max_bpm - min_bpm) * y_pos

            # Update note interval based on BPM with minimum interval to prevent pitch artifacts
            calculated_interval = 60.0 / (self.current_bpm * 4)  # 16th notes
            min_interval = 0.08  # 80ms minimum to prevent audio artifacts at high BPM
            self.note_interval = max(calculated_interval, min_interval)

        # Determine if arpeggiation is active
        self.is_playing = self.current_pattern != "none" and base_frequency > 0

        return self.get_current_state()

    def get_rhythm_gate(self, current_time: float) -> Tuple[bool, float, int]:
        """
        Get the current rhythm gate state for arpeggiation.

        Args:
            current_time: Current timestamp

        Returns:
            Tuple of (is_note_active, volume_multiplier, chord_note_index)
        """
        if not self.is_playing or self.current_pattern == "none":
            # No arpeggiation - return full chord state
            return True, 1.0, -1  # -1 means play full chord

        # Check if it's time for the next note
        if current_time - self.last_note_time >= self.note_interval:
            self._advance_pattern()
            self.last_note_time = current_time

        # Get current note from pattern sequence for true arpeggiation
        pattern_config = ARPEGGIATOR_CONFIG["patterns"][self.current_pattern]
        sequence = pattern_config["sequence"]

        if not sequence:
            return True, 1.0, -1  # Play full chord

        # Get the chord note index from the sequence (this creates proper arpeggiation)
        chord_note_index = sequence[self.pattern_position % len(sequence)]

        # Volume is consistent for arpeggiation (individual notes should be clear)
        volume_multiplier = 1.0

        # Return rhythm gate: note is active, consistent volume, specific chord note
        return True, volume_multiplier, chord_note_index

    def _advance_pattern(self):
        """Advance to the next position in the current pattern."""
        pattern_config = ARPEGGIATOR_CONFIG["patterns"][self.current_pattern]
        sequence = pattern_config["sequence"]

        if sequence:
            self.pattern_position = (self.pattern_position + 1) % len(sequence)

    def get_current_state(self) -> Dict[str, any]:
        """Get current arpeggiator state for UI display."""
        pattern_config = ARPEGGIATOR_CONFIG["patterns"].get(
            self.current_pattern, ARPEGGIATOR_CONFIG["patterns"]["none"]
        )

        return {
            "pattern_name": pattern_config["name"],
            "pattern_key": self.current_pattern,
            "bpm": self.current_bpm,
            "is_playing": self.is_playing,
            "position": self.pattern_position,
            "sequence_length": len(pattern_config["sequence"]),
            "chord_type": self.current_chord_type,
            "base_frequency": self.current_base_frequency,
        }

    def reset_pattern(self):
        """Reset pattern position to beginning."""
        self.pattern_position = 0
        self.last_note_time = 0.0

    def get_pattern_info(self) -> Dict[str, str]:
        """Get information about all available patterns."""
        return {
            key: config["name"]
            for key, config in ARPEGGIATOR_CONFIG["patterns"].items()
        }
