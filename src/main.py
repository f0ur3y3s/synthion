#!/usr/bin/env python3
"""
Main application for the hybrid hand tracking music system.
Integrates all components for real-time gesture-controlled music generation.
"""

import cv2
import time
import numpy as np
import threading
from typing import Optional, Dict, Any

from hand_tracker import HandTracker, ExponentialSmoother
from dual_spatial_mapper import DualSpatialMapper
from dual_gesture_classifier import DualGestureClassifier
from arpeggiator import Arpeggiator
from audio_engine import AudioEngine
from help_system import HelpSystem, HelpMode
from performance_monitor import PerformanceMonitor
from config import (
    VIDEO_CONFIG,
    UI_COLORS,
    GestureMode,
    CALIBRATION_CONFIG,
    PERFORMANCE_CONFIG,
    FREQUENCY_CONFIG,
    LANDMARKS,
    ARPEGGIATOR_CONFIG,
)


class HybridHandMusicApp:
    """Main application class coordinating all subsystems."""

    def __init__(self):
        # Initialize components
        self.hand_tracker = HandTracker()
        self.spatial_mapper = DualSpatialMapper()
        self.gesture_classifier = DualGestureClassifier()
        self.arpeggiator = Arpeggiator()
        self.audio_engine = AudioEngine()
        self.help_system = HelpSystem()
        self.performance_monitor = PerformanceMonitor()

        # Video capture
        self.cap = None
        self.running = False

        # Performance monitoring
        self.fps_counter = 0
        self.fps_start_time = time.time()
        self.current_fps = 0

        # UI state
        self.show_debug_info = True
        self.show_landmarks = True

        # Wrist position smoothing for stable scale indicators
        self.left_wrist_smoother = ExponentialSmoother(
            0.8
        )  # High smoothing for stability
        self.right_wrist_smoother = ExponentialSmoother(0.8)

    def initialize(self) -> bool:
        """Initialize the application and all subsystems."""
        print("Initializing Hybrid Hand Music App...")

        # Initialize video capture
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            print("Error: Could not open webcam")
            return False

        # Set video properties
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, VIDEO_CONFIG["width"])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, VIDEO_CONFIG["height"])
        self.cap.set(cv2.CAP_PROP_FPS, VIDEO_CONFIG["fps"])

        # Start audio engine
        self.audio_engine.start()

        # Create initial window
        cv2.namedWindow("Hybrid Hand Music - Dual Hand Control", cv2.WINDOW_NORMAL)
        cv2.resizeWindow(
            "Hybrid Hand Music - Dual Hand Control",
            VIDEO_CONFIG["width"],
            VIDEO_CONFIG["height"],
        )

        print("Initialization complete!")
        return True

    def run(self):
        """Main application loop."""
        if not self.initialize():
            return

        self.running = True
        print("\nStarting hand tracking music system...")
        print("Controls:")
        print("  ESC/Q: Quit")
        print("  H: Help system")
        print("  T: Start tutorial")
        print("  D: Toggle debug info")
        print("  L: Toggle landmarks")
        print("  R: Reset calibration")
        print("\nDual-Hand Control:")
        print("LEFT HAND - Chord Modes (Finger Counting):")
        print("  0 Fingers: Muted (silence)")
        print("  1 Finger: Major chord")
        print("  2 Fingers: Minor chord")
        print("  3 Fingers: Augmented chord")
        print("  4 Fingers: Diminished chord")
        print("  5 Fingers: Suspended chord")
        print("RIGHT HAND - Arpeggiation Patterns:")
        print("  0 Fingers: Full chord")
        print("  1 Finger: Up arpeggio")
        print("  2 Fingers: Down arpeggio")
        print("  3 Fingers: Up-down arpeggio")
        print("  4 Fingers: Broken chord")
        print("  5 Fingers: Complex pattern")
        print("\nPress H for interactive help or T for guided tutorial!")

        try:
            while self.running:
                try:
                    success = self._process_frame()
                    if not success:
                        break

                    # Handle keyboard input
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27 or key == ord("q"):  # ESC or Q
                        break
                    elif self.help_system.handle_keypress(key):
                        # Help system handled the keypress
                        pass
                    elif key == ord("d"):
                        self.show_debug_info = not self.show_debug_info
                    elif key == ord("l"):
                        self.show_landmarks = not self.show_landmarks
                    elif key == ord("r"):
                        self._reset_calibration()

                except Exception as e:
                    print(f"Frame processing error: {e}")
                    # Continue running, just skip this frame
                    continue

        except KeyboardInterrupt:
            print("\nInterrupted by user")

        finally:
            self._cleanup()

    def _process_frame(self) -> bool:
        """Process a single frame from the webcam with dual-hand support."""
        ret, frame = self.cap.read()
        if not ret:
            print("Error: Could not read frame")
            return False

        # Flip frame horizontally if configured
        if VIDEO_CONFIG["flip_horizontal"]:
            frame = cv2.flip(frame, 1)

        # Process dual hand tracking
        annotated_frame, left_hand_data, right_hand_data = (
            self.hand_tracker.process_frame(frame)
        )

        # Get current timestamp
        current_time = time.time()

        # Initialize gesture variables
        left_gesture = GestureMode.IDLE
        left_confidence = 0.0
        right_finger_count = 0
        right_confidence = 0.0

        # Process dual gesture recognition
        left_gesture, left_confidence, right_finger_count, right_confidence = (
            self.gesture_classifier.classify_gestures(
                left_hand_data, right_hand_data, current_time
            )
        )

        # Process left hand (chord control)
        left_audio_params = {"frequency": 0, "volume": 0}
        if left_hand_data:
            left_audio_params = self.spatial_mapper.map_left_hand_parameters(
                left_hand_data["spatial_position"],
                left_hand_data["distance_estimate"],
                left_gesture,
            )

            # Update left hand calibration if not complete
            if not self.spatial_mapper.is_calibrated("left"):
                bbox = left_hand_data["bounding_box"]
                hand_size = (bbox["width"] * bbox["height"]) / (
                    VIDEO_CONFIG["width"] * VIDEO_CONFIG["height"]
                )
                self.spatial_mapper.update_left_hand_calibration(
                    left_hand_data["spatial_position"],
                    left_hand_data["distance_estimate"],
                    hand_size,
                )

        # Process right hand (arpeggio control)
        right_audio_params = {
            "speed_bpm": 120,
            "volume_modifier": 1.0,
            "accent_strength": 0.5,
        }
        if right_hand_data:
            right_audio_params = self.spatial_mapper.map_right_hand_parameters(
                right_hand_data["spatial_position"],
                right_hand_data["distance_estimate"],
                right_finger_count,
            )

            # Update right hand calibration if not complete
            if not self.spatial_mapper.is_calibrated("right"):
                bbox = right_hand_data["bounding_box"]
                hand_size = (bbox["width"] * bbox["height"]) / (
                    VIDEO_CONFIG["width"] * VIDEO_CONFIG["height"]
                )
                self.spatial_mapper.update_right_hand_calibration(
                    right_hand_data["spatial_position"],
                    right_hand_data["distance_estimate"],
                    hand_size,
                )

        # Update arpeggiator
        arpeggiator_state = self.arpeggiator.update_parameters(
            right_finger_count,
            right_hand_data["spatial_position"] if right_hand_data else None,
            left_gesture.value if left_gesture != GestureMode.IDLE else "major",
            left_audio_params["frequency"],
        )

        # Get current rhythm gate state (house music arpeggiation)
        rhythm_active, rhythm_volume, chord_note_index = self.arpeggiator.get_rhythm_gate(current_time)

        # Apply right hand volume modifier to rhythm volume
        final_rhythm_volume = rhythm_volume * right_audio_params["volume_modifier"]

        # Update audio engine with house music arpeggiation parameters
        self.audio_engine.update_dual_parameters(
            left_audio_params["frequency"],
            left_audio_params["volume"],
            left_gesture,
            rhythm_active,
            final_rhythm_volume,
            chord_note_index,
        )

        # Draw UI overlay
        display_frame = self._draw_dual_ui_overlay(
            annotated_frame,
            left_hand_data,
            right_hand_data,
            left_gesture,
            left_confidence,
            right_finger_count,
            right_confidence,
            left_audio_params,
            right_audio_params,
            arpeggiator_state,
            rhythm_active,
            chord_note_index,
        )

        # Draw help overlay on top (legacy compatibility)
        display_frame = self.help_system.draw_help_overlay(
            display_frame, left_gesture, left_audio_params, self.performance_monitor
        )

        # Display frame
        cv2.imshow("Hybrid Hand Music - Dual Hand Control", display_frame)

        # Update FPS counter
        self._update_fps_counter()

        # Update performance monitoring
        audio_info = self.audio_engine.get_audio_info()
        self.performance_monitor.update_performance_metrics(
            self.current_fps,
            left_hand_data is not None or right_hand_data is not None,
            (left_confidence + right_confidence) / 2,
            audio_info,
        )

        return True

    def _draw_dual_ui_overlay(
        self,
        frame: np.ndarray,
        left_hand_data: Optional[Dict],
        right_hand_data: Optional[Dict],
        left_gesture: GestureMode,
        left_confidence: float,
        right_finger_count: int,
        right_confidence: float,
        left_audio_params: Dict[str, Any],
        right_audio_params: Dict[str, Any],
        arpeggiator_state: Dict[str, Any],
        rhythm_active: bool,
        chord_note_index: int,
    ) -> np.ndarray:
        """Draw dual-hand UI overlay with separate left and right hand information."""
        overlay = frame.copy()
        height, width = frame.shape[:2]

        # Left hand info (top-left) - Chord control
        left_color = UI_COLORS["gesture_indicator"].get(left_gesture, UI_COLORS["text"])
        cv2.rectangle(overlay, (10, 10), (300, 100), left_color, -1)
        cv2.putText(
            overlay,
            f"LEFT: {left_gesture.value.upper()}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            overlay,
            f"Confidence: {left_confidence:.1f}",
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        # Show the base frequency with house chord type (frequency stays consistent)
        base_freq = left_audio_params.get("frequency", 0)
        if base_freq > 0:
            # Get house chord type name
            from config import CHORD_CONFIG
            gesture_to_chord = {
                "major": "Maj7",
                "minor": "m7",
                "augmented": "9th",
                "diminished": "m9",
                "suspended": "Sus2"
            }
            chord_name = gesture_to_chord.get(left_gesture.value, "Maj7")

            # Add arpeggiation indicator
            arpeggio_indicator = ""
            if arpeggiator_state.get("is_playing", False):
                if chord_note_index >= 0:
                    note_names = ["Root", "3rd", "5th", "7th", "9th"]
                    if chord_note_index < len(note_names):
                        arpeggio_indicator = f" ({note_names[chord_note_index]})"
                else:
                    arpeggio_indicator = " (Full)"

            cv2.putText(
                overlay,
                f"{base_freq:.1f}Hz {chord_name}{arpeggio_indicator}",
                (15, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1,
            )

        # Right hand info (top-right) - Arpeggio control
        pattern_name = arpeggiator_state.get("pattern_name", "None")
        cv2.rectangle(overlay, (width - 300, 10), (width - 10, 100), (0, 165, 255), -1)
        cv2.putText(
            overlay,
            f"RIGHT: {pattern_name}",
            (width - 290, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            overlay,
            f"Fingers: {right_finger_count}",
            (width - 290, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )
        cv2.putText(
            overlay,
            f"BPM: {arpeggiator_state.get('bpm', 0):.0f}",
            (width - 290, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )

        # Draw wrist position indicators and scales (with error handling)
        try:
            self._draw_wrist_indicators(
                overlay,
                left_hand_data,
                right_hand_data,
                left_audio_params,
                right_audio_params,
                arpeggiator_state,
                rhythm_active,
                chord_note_index,
            )
        except Exception as e:
            print(f"Error drawing wrist indicators: {e}")

        # Draw musical scales (with error handling)
        try:
            self._draw_musical_scales(
                overlay,
                left_hand_data,
                right_hand_data,
                left_audio_params,
                right_audio_params,
                arpeggiator_state,
                rhythm_active,
                chord_note_index,
            )
        except Exception as e:
            print(f"Error drawing musical scales: {e}")

        # Calibration status (top-center)
        left_cal = self.spatial_mapper.is_calibrated("left")
        right_cal = self.spatial_mapper.is_calibrated("right")
        if not (left_cal and right_cal):
            left_prog = self.spatial_mapper.get_calibration_progress("left")
            right_prog = self.spatial_mapper.get_calibration_progress("right")
            cv2.putText(
                overlay,
                f"Calibrating: L:{left_prog:.0f}% R:{right_prog:.0f}%",
                (width // 2 - 150, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2,
            )

        # Performance info (bottom-left)
        cv2.putText(
            overlay,
            f"FPS: {self.current_fps:.1f}",
            (10, height - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            UI_COLORS["text"],
            1,
        )

        # Instructions (bottom-right)
        instructions = ["ESC: Quit", "H: Help", "D: Debug", "R: Reset"]
        for i, instruction in enumerate(instructions):
            y_pos = height - 10 - (len(instructions) - 1 - i) * 20
            cv2.putText(
                overlay,
                instruction,
                (width - 160, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                UI_COLORS["text"],
                1,
            )

        return overlay

    def _draw_wrist_indicators(
        self,
        overlay: np.ndarray,
        left_hand_data: Optional[Dict],
        right_hand_data: Optional[Dict],
        left_audio_params: Dict[str, Any],
        right_audio_params: Dict[str, Any],
        arpeggiator_state: Dict[str, Any],
        rhythm_active: bool,
        chord_note_index: int,
    ):
        """Draw wrist position indicators with PITCH and BPM labels."""
        height, width = overlay.shape[:2]

        # Left hand wrist indicator (PITCH control)
        if left_hand_data:
            landmarks = left_hand_data["landmarks"]
            wrist_pos = landmarks[LANDMARKS["WRIST"]]

            # Draw large blue circle for left wrist (PITCH)
            cv2.circle(
                overlay, (int(wrist_pos[0]), int(wrist_pos[1])), 12, (255, 0, 0), -1
            )  # Blue circle
            cv2.circle(
                overlay, (int(wrist_pos[0]), int(wrist_pos[1])), 15, (255, 255, 255), 2
            )  # White border
            cv2.putText(
                overlay,
                "PITCH",
                (int(wrist_pos[0]) + 20, int(wrist_pos[1]) - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2,
            )

        # Right hand wrist indicator (BPM control)
        if right_hand_data:
            landmarks = right_hand_data["landmarks"]
            wrist_pos = landmarks[LANDMARKS["WRIST"]]

            # Draw large orange circle for right wrist (BPM)
            cv2.circle(
                overlay, (int(wrist_pos[0]), int(wrist_pos[1])), 12, (0, 165, 255), -1
            )  # Orange circle
            cv2.circle(
                overlay, (int(wrist_pos[0]), int(wrist_pos[1])), 15, (255, 255, 255), 2
            )  # White border
            cv2.putText(
                overlay,
                "BPM",
                (int(wrist_pos[0]) + 20, int(wrist_pos[1]) - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 165, 255),
                2,
            )

    def _draw_musical_scales(
        self,
        overlay: np.ndarray,
        left_hand_data: Optional[Dict],
        right_hand_data: Optional[Dict],
        left_audio_params: Dict[str, Any],
        right_audio_params: Dict[str, Any],
        arpeggiator_state: Dict[str, Any],
        rhythm_active: bool,
        chord_note_index: int,
    ):
        """Draw musical scales for both hands on the sides of the frame."""
        height, width = overlay.shape[:2]

        # Left side - Pitch scale (for left hand ONLY)
        if left_hand_data and left_hand_data.get("hand_type") == "Left":
            self._draw_pitch_scale(overlay, left_hand_data, left_audio_params, rhythm_active, chord_note_index, "left")

        # Right side - BPM scale (for right hand ONLY)
        if right_hand_data and right_hand_data.get("hand_type") == "Right":
            self._draw_bpm_scale(
                overlay, right_hand_data, right_audio_params, arpeggiator_state, "right"
            )

    def _draw_pitch_scale(
        self,
        overlay: np.ndarray,
        hand_data: Optional[Dict],
        audio_params: Dict[str, Any],
        rhythm_active: bool,
        chord_note_index: int,
        side: str,
    ):
        """Draw pitch scale on the left side."""
        height, width = overlay.shape[:2]

        # Get frequency range
        freq_min = FREQUENCY_CONFIG["min_freq"]  # A4 = 440Hz
        freq_max = FREQUENCY_CONFIG["max_freq"]  # A5 = 880Hz

        # Musical note names for one octave (A4 to A5)
        note_names = [
            "A4",
            "A#4",
            "B4",
            "C5",
            "C#5",
            "D5",
            "D#5",
            "E5",
            "F5",
            "F#5",
            "G5",
            "G#5",
            "A5",
        ]

        # Calculate frequencies for each semitone
        step_frequencies = []
        for i in range(13):
            freq = freq_min * (2 ** (i / 12))
            step_frequencies.append(freq)

        # Scale position - moved towards center
        scale_x = width // 4  # 1/4 from left edge
        scale_top = 120
        scale_bottom = height - 120
        scale_height = scale_bottom - scale_top

        # Draw scale background
        cv2.rectangle(
            overlay,
            (scale_x - 5, scale_top),
            (scale_x + 90, scale_bottom),
            (40, 40, 40),
            -1,
        )
        cv2.rectangle(
            overlay,
            (scale_x - 5, scale_top),
            (scale_x + 90, scale_bottom),
            (255, 0, 0),
            2,
        )

        # Draw frequency markers
        for i, (freq, note) in enumerate(zip(step_frequencies, note_names)):
            y_pos = int(scale_bottom - (i / 12) * scale_height)

            # Draw tick mark
            cv2.line(
                overlay, (scale_x - 3, y_pos), (scale_x + 3, y_pos), (255, 255, 255), 2
            )

            # Draw note name
            cv2.putText(
                overlay,
                note,
                (scale_x + 8, y_pos + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 255),
                1,
            )

            # Draw frequency for key notes
            if i % 3 == 0:
                freq_text = f"{freq:.0f}Hz"
                cv2.putText(
                    overlay,
                    freq_text,
                    (scale_x + 35, y_pos + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.3,
                    (200, 200, 200),
                    1,
                )

        # Draw scale title
        cv2.putText(
            overlay,
            "PITCH",
            (scale_x - 5, scale_top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2,
        )
        cv2.putText(
            overlay,
            "SCALE",
            (scale_x - 5, scale_top - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2,
        )

        # Draw current LEFT HAND WRIST position indicator
        if hand_data and hand_data.get("hand_type") == "Left":
            # ALWAYS use raw wrist position for display, independent of audio parameters
            if "landmarks" in hand_data:
                landmarks = hand_data["landmarks"]
                wrist_pos = landmarks[LANDMARKS["WRIST"]]
                # Convert wrist pixel position to normalized Y coordinate
                height, width = overlay.shape[:2]
                raw_wrist_y_norm = 1.0 - (
                    wrist_pos[1] / height
                )  # Invert Y for intuitive control
                # Apply smoothing to reduce jumping
                wrist_y_norm = self.left_wrist_smoother.update(raw_wrist_y_norm)
            else:
                wrist_y_norm = hand_data["spatial_position"]["y"]

            # Use fixed calibration bounds (avoid dynamic bounds that could cause jumping)
            if self.spatial_mapper.left_calibrated:
                y_min, y_max = self.spatial_mapper.left_calibration_data[
                    "spatial_bounds"
                ]["y"]
            else:
                y_min, y_max = 0.2, 0.8  # Default bounds during calibration

            y_normalized = np.clip((wrist_y_norm - y_min) / (y_max - y_min), 0.0, 1.0)
            display_freq = freq_min + (freq_max - freq_min) * y_normalized
            y_indicator = int(scale_bottom - y_normalized * scale_height)

            # Color based on whether audio is active (base frequency stays consistent)
            base_freq = audio_params.get("frequency", 0)
            if base_freq > 0:
                if rhythm_active and chord_note_index >= 0:
                    color = (0, 255, 0)  # Green for house arpeggiation
                    note_names = ["ROOT", "3RD", "5TH", "7TH", "9TH"]
                    if chord_note_index < len(note_names):
                        status = note_names[chord_note_index]
                    else:
                        status = "ARP"
                elif rhythm_active:
                    color = (0, 255, 0)  # Green for full house chord
                    status = "HOUSE"
                else:
                    color = (0, 255, 0)  # Green for chord mode
                    status = "CHORD"
                actual_freq = base_freq  # Always the same base frequency
            else:
                color = (0, 255, 255)  # Cyan for position tracking
                status = "POSITION"
                actual_freq = display_freq

            # Draw position indicator
            cv2.circle(overlay, (scale_x - 15, y_indicator), 6, color, -1)
            cv2.circle(overlay, (scale_x - 15, y_indicator), 8, (255, 255, 255), 1)

            # Draw frequency line
            cv2.line(
                overlay,
                (scale_x - 20, y_indicator),
                (scale_x + 90, y_indicator),
                color,
                1,
            )

            # Show actual frequency being played
            freq_text = f"{actual_freq:.1f}Hz"
            cv2.putText(
                overlay,
                freq_text,
                (scale_x - 80, y_indicator + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
            )

            # Debug info
            cv2.putText(
                overlay,
                f"L:{status}",
                (scale_x - 80, y_indicator + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                color,
                1,
            )

    def _draw_bpm_scale(
        self,
        overlay: np.ndarray,
        hand_data: Optional[Dict],
        audio_params: Dict[str, Any],
        arpeggiator_state: Dict[str, Any],
        side: str,
    ):
        """Draw BPM scale on the right side."""
        height, width = overlay.shape[:2]

        # Get BPM range
        bpm_min = ARPEGGIATOR_CONFIG["min_speed_bpm"]  # 60 BPM
        bpm_max = ARPEGGIATOR_CONFIG["max_speed_bpm"]  # 300 BPM

        # Scale position - moved towards center
        scale_x = width - (width // 4)  # 1/4 from right edge
        scale_top = 120
        scale_bottom = height - 120
        scale_height = scale_bottom - scale_top

        # Draw scale background
        cv2.rectangle(
            overlay,
            (scale_x - 5, scale_top),
            (scale_x + 90, scale_bottom),
            (40, 40, 40),
            -1,
        )
        cv2.rectangle(
            overlay,
            (scale_x - 5, scale_top),
            (scale_x + 90, scale_bottom),
            (0, 165, 255),
            2,
        )

        # Draw BPM markers
        bpm_steps = [60, 80, 100, 120, 150, 180, 200, 240, 300]
        for bpm in bpm_steps:
            if bpm <= bpm_max:
                normalized_pos = (bpm - bpm_min) / (bpm_max - bpm_min)
                y_pos = int(scale_bottom - normalized_pos * scale_height)

                # Draw tick mark
                cv2.line(
                    overlay,
                    (scale_x - 3, y_pos),
                    (scale_x + 3, y_pos),
                    (255, 255, 255),
                    2,
                )

                # Draw BPM value
                cv2.putText(
                    overlay,
                    f"{bpm}",
                    (scale_x + 8, y_pos + 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1,
                )

        # Draw scale title
        cv2.putText(
            overlay,
            "BPM",
            (scale_x - 5, scale_top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 165, 255),
            2,
        )
        cv2.putText(
            overlay,
            "SCALE",
            (scale_x - 5, scale_top - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 165, 255),
            2,
        )

        # Draw current RIGHT HAND WRIST position indicator
        if hand_data and hand_data.get("hand_type") == "Right":
            # ALWAYS use raw wrist position for display, independent of arpeggiator state
            if "landmarks" in hand_data:
                landmarks = hand_data["landmarks"]
                wrist_pos = landmarks[LANDMARKS["WRIST"]]
                # Convert wrist pixel position to normalized Y coordinate
                height, width = overlay.shape[:2]
                raw_wrist_y_norm = 1.0 - (
                    wrist_pos[1] / height
                )  # Invert Y for intuitive control
                # Apply smoothing to reduce jumping
                wrist_y_norm = self.right_wrist_smoother.update(raw_wrist_y_norm)
            else:
                wrist_y_norm = hand_data["spatial_position"]["y"]

            # Use fixed calibration bounds (avoid dynamic bounds that could cause jumping)
            if self.spatial_mapper.right_calibrated:
                y_min, y_max = self.spatial_mapper.right_calibration_data[
                    "spatial_bounds"
                ]["y"]
            else:
                y_min, y_max = 0.2, 0.8  # Default bounds during calibration

            y_normalized = np.clip((wrist_y_norm - y_min) / (y_max - y_min), 0.0, 1.0)
            display_bpm = bpm_min + (bpm_max - bpm_min) * y_normalized
            y_indicator = int(scale_bottom - y_normalized * scale_height)

            # Color based on whether arpeggiator is active
            actual_bpm = arpeggiator_state.get("bpm", 0)
            is_arpeggio_active = arpeggiator_state.get("is_playing", False)
            if is_arpeggio_active and actual_bpm > 0:
                color = (0, 255, 0)  # Green for active arpeggiator
                status = "ACTIVE"
            else:
                color = (255, 165, 0)  # Orange for position tracking
                status = "POSITION"

            # Draw position indicator
            cv2.circle(overlay, (scale_x - 15, y_indicator), 6, color, -1)
            cv2.circle(overlay, (scale_x - 15, y_indicator), 8, (255, 255, 255), 1)

            # Draw BPM line
            cv2.line(
                overlay,
                (scale_x - 20, y_indicator),
                (scale_x + 90, y_indicator),
                color,
                1,
            )

            # Show BPM value (display calculated from wrist, not arpeggiator state)
            bpm_text = f"{display_bpm:.0f}"
            cv2.putText(
                overlay,
                bpm_text,
                (scale_x - 60, y_indicator + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                color,
                1,
            )

            # Debug info
            cv2.putText(
                overlay,
                f"R:{status}",
                (scale_x - 60, y_indicator + 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                color,
                1,
            )

    def _draw_ui_overlay(
        self,
        frame: np.ndarray,
        hand_data: Optional[Dict],
        gesture: GestureMode,
        confidence: float,
        audio_params: Dict[str, Any],
    ) -> np.ndarray:
        """Draw UI overlay with gesture mode, parameters, and debug info."""
        overlay = frame.copy()
        height, width = frame.shape[:2]

        # Gesture mode indicator (top-left)
        mode_color = UI_COLORS["gesture_indicator"].get(gesture, UI_COLORS["text"])
        cv2.rectangle(overlay, (10, 10), (200, 60), mode_color, -1)
        cv2.putText(
            overlay,
            f"Mode: {gesture.value.upper()}",
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            overlay,
            f"Confidence: {confidence:.1f}",
            (15, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 255, 255),
            1,
        )

        # Audio parameters (top-right)
        if audio_params.get("frequency", 0) > 0:
            freq_text = f"Freq: {audio_params['frequency']:.1f} Hz"
            vol_text = f"Vol: {audio_params['volume']:.2f}"
        else:
            freq_text = "Freq: MUTED"
            vol_text = "Vol: 0.00"

        cv2.putText(
            overlay,
            freq_text,
            (width - 200, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            UI_COLORS["text"],
            1,
        )
        cv2.putText(
            overlay,
            vol_text,
            (width - 200, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            UI_COLORS["text"],
            1,
        )

        # Calibration status (top-center)
        if not self.spatial_mapper.is_calibrated():
            progress = self.spatial_mapper.get_calibration_progress()
            cv2.putText(
                overlay,
                f"Calibrating: {progress:.0f}%",
                (width // 2 - 80, 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

        # Debug information
        if self.show_debug_info:
            self._draw_debug_info(overlay, hand_data, gesture)

        # Performance info (bottom-left)
        perf_summary = self.performance_monitor.get_performance_summary()

        # FPS with color coding
        fps_color = UI_COLORS["text"]
        if perf_summary["avg_fps"] < 20:
            fps_color = (0, 0, 255)  # Red for low FPS
        elif perf_summary["avg_fps"] < 25:
            fps_color = (0, 255, 255)  # Yellow for moderate FPS

        cv2.putText(
            overlay,
            f"FPS: {self.current_fps:.1f}",
            (10, height - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            fps_color,
            1,
        )

        # Performance status
        status_color = {
            "excellent": (0, 255, 0),
            "good": (0, 255, 255),
            "fair": (0, 165, 255),
            "poor": (0, 0, 255),
        }.get(perf_summary["status"], UI_COLORS["text"])

        cv2.putText(
            overlay,
            f"Status: {perf_summary['status'].upper()}",
            (10, height - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            status_color,
            1,
        )

        # Show critical issues
        high_priority_issues = self.performance_monitor.get_high_priority_issues()
        if high_priority_issues:
            issue_text = f"⚠ {len(high_priority_issues)} issue(s)"
            cv2.putText(
                overlay,
                issue_text,
                (10, height - 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 0, 255),
                1,
            )

        # Instructions (bottom-right)
        instructions = ["ESC: Quit", "H: Help", "T: Tutorial", "D: Debug", "R: Reset"]
        for i, instruction in enumerate(instructions):
            y_pos = height - 10 - (len(instructions) - 1 - i) * 18
            cv2.putText(
                overlay,
                instruction,
                (width - 140, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                UI_COLORS["text"],
                1,
            )

        # Draw frequency step indicators (right side)
        self._draw_frequency_steps(overlay, hand_data, audio_params, gesture)

        return overlay

    def _draw_frequency_steps(
        self,
        overlay: np.ndarray,
        hand_data: Optional[Dict],
        audio_params: Dict[str, Any],
        gesture: GestureMode,
    ):
        """Draw frequency step indicators on the right side of the frame."""
        height, width = overlay.shape[:2]

        # Get frequency range from spatial mapper
        freq_min = FREQUENCY_CONFIG["min_freq"]  # A4 = 440Hz
        freq_max = FREQUENCY_CONFIG["max_freq"]  # A5 = 880Hz

        # Musical note names for one octave (A4 to A5)
        note_names = [
            "A4",
            "A#4",
            "B4",
            "C5",
            "C#5",
            "D5",
            "D#5",
            "E5",
            "F5",
            "F#5",
            "G5",
            "G#5",
            "A5",
        ]

        # Calculate frequencies for each semitone (12-tone equal temperament)
        step_frequencies = []
        for i in range(13):  # 13 steps from A4 to A5 (inclusive)
            freq = freq_min * (2 ** (i / 12))  # 12-tone equal temperament formula
            step_frequencies.append(freq)

        # Draw frequency scale on the right edge
        scale_x = width - 80
        scale_top = 80
        scale_bottom = height - 120
        scale_height = scale_bottom - scale_top

        # Draw scale background
        cv2.rectangle(
            overlay,
            (scale_x - 5, scale_top),
            (scale_x + 70, scale_bottom),
            (40, 40, 40),
            -1,
        )
        cv2.rectangle(
            overlay,
            (scale_x - 5, scale_top),
            (scale_x + 70, scale_bottom),
            UI_COLORS["text"],
            1,
        )

        # Draw frequency markers
        for i, (freq, note) in enumerate(zip(step_frequencies, note_names)):
            # Calculate Y position (inverted - top is higher frequency)
            y_pos = int(scale_bottom - (i / 12) * scale_height)

            # Draw tick mark
            cv2.line(
                overlay,
                (scale_x - 3, y_pos),
                (scale_x + 3, y_pos),
                UI_COLORS["text"],
                1,
            )

            # Draw note name
            cv2.putText(
                overlay,
                note,
                (scale_x + 8, y_pos + 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                UI_COLORS["text"],
                1,
            )

            # Draw frequency (for key notes)
            if i % 3 == 0:  # Show frequency for every 3rd note to avoid clutter
                freq_text = f"{freq:.0f}Hz"
                cv2.putText(
                    overlay,
                    freq_text,
                    (scale_x + 25, y_pos + 3),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.25,
                    (180, 180, 180),
                    1,
                )

        # Draw scale title
        cv2.putText(
            overlay,
            "PITCH",
            (scale_x, scale_top - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            UI_COLORS["text"],
            1,
        )
        cv2.putText(
            overlay,
            "SCALE",
            (scale_x, scale_top - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            UI_COLORS["text"],
            1,
        )

        # Draw current hand position indicator if hand is detected
        if hand_data:
            # Always calculate the frequency that WOULD be played at this position
            # regardless of mode, to avoid jumps when transitioning between modes
            hand_y = hand_data["spatial_position"]["y"]

            # Apply the same calibration bounds as spatial mapper
            y_min, y_max = self.spatial_mapper.calibration_data["spatial_bounds"]["y"]
            y_normalized = np.clip((hand_y - y_min) / (y_max - y_min), 0.0, 1.0)

            # Calculate display frequency using same method as spatial mapper
            display_freq = freq_min + (freq_max - freq_min) * y_normalized

            # Calculate Y position on the scale based on this frequency
            if display_freq >= freq_min and display_freq <= freq_max:
                # Convert frequency to logarithmic position on scale (matching musical intervals)
                freq_ratio = display_freq / freq_min
                semitone_pos = 12 * np.log2(freq_ratio)  # 0-12 semitones
                normalized_pos = semitone_pos / 12  # 0-1 range
                y_indicator = int(scale_bottom - normalized_pos * scale_height)
            else:
                # Default to bottom if frequency is out of range
                y_indicator = scale_bottom

            # Choose colors based on whether audio is active
            is_audio_active = audio_params.get("frequency", 0) > 0
            if is_audio_active:
                # Active audio - bright green
                circle_color = (0, 255, 0)
                line_color = (0, 255, 0)
                text_color = (0, 255, 0)
                indicator_text = "ACTIVE"
            else:
                # No audio - yellow/orange to show position tracking
                circle_color = (0, 165, 255)  # Orange
                line_color = (0, 165, 255)
                text_color = (0, 165, 255)
                indicator_text = "POSITION"

            # Draw position indicator
            cv2.circle(overlay, (scale_x - 10, y_indicator), 4, circle_color, -1)
            cv2.circle(overlay, (scale_x - 10, y_indicator), 5, (255, 255, 255), 1)

            # Draw position line across scale
            cv2.line(
                overlay,
                (scale_x - 15, y_indicator),
                (scale_x + 70, y_indicator),
                line_color,
                1,
            )

            # Show frequency value that would be played at this position
            freq_text = f"{display_freq:.1f}Hz"
            cv2.putText(
                overlay,
                freq_text,
                (scale_x - 70, y_indicator + 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                text_color,
                1,
            )

            # Show status indicator
            cv2.putText(
                overlay,
                indicator_text,
                (scale_x - 70, y_indicator - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.25,
                text_color,
                1,
            )

    def _draw_debug_info(
        self, overlay: np.ndarray, hand_data: Optional[Dict], gesture: GestureMode
    ):
        """Draw detailed debug information."""
        if not hand_data:
            return

        height, width = overlay.shape[:2]
        debug_start_y = 80

        # Palm (wrist) position for pitch control
        pos = hand_data["spatial_position"]
        cv2.putText(
            overlay,
            f"Palm Position: X:{pos['x']:.2f} Y:{pos['y']:.2f} Z:{pos['z']:.2f}",
            (10, debug_start_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            UI_COLORS["text"],
            1,
        )

        # Distance estimate
        dist = hand_data["distance_estimate"]
        cv2.putText(
            overlay,
            f"Distance: {dist:.3f}",
            (10, debug_start_y + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            UI_COLORS["text"],
            1,
        )

        # Bounding box info
        bbox = hand_data["bounding_box"]
        cv2.putText(
            overlay,
            f"Hand Size: {bbox['width']}x{bbox['height']}",
            (10, debug_start_y + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            UI_COLORS["text"],
            1,
        )

        # Draw bounding box
        cv2.rectangle(
            overlay,
            (bbox["x_min"], bbox["y_min"]),
            (bbox["x_max"], bbox["y_max"]),
            (0, 255, 0),
            2,
        )

        # Highlight the wrist (palm position) that controls pitch
        landmarks = hand_data["landmarks"]
        wrist_pos = landmarks[LANDMARKS["WRIST"]]
        cv2.circle(
            overlay, (int(wrist_pos[0]), int(wrist_pos[1])), 8, (255, 0, 255), -1
        )  # Magenta circle
        cv2.circle(
            overlay, (int(wrist_pos[0]), int(wrist_pos[1])), 10, (255, 255, 255), 2
        )  # White border
        cv2.putText(
            overlay,
            "PITCH",
            (int(wrist_pos[0]) + 15, int(wrist_pos[1]) - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255, 0, 255),
            1,
        )

        # Gesture classifier info
        gesture_info = self.gesture_classifier.get_gesture_info()
        cv2.putText(
            overlay,
            f"History: {gesture_info['history_length']}/3",
            (10, debug_start_y + 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            UI_COLORS["text"],
            1,
        )

        # Show finger states and count for debugging
        if hand_data:
            landmark_positions = self.hand_tracker.get_landmark_positions(hand_data)
            finger_states = self.gesture_classifier.get_finger_states(
                landmark_positions
            )
            gesture_info = self.gesture_classifier.get_gesture_info()

            finger_text = f"Fingers: T:{int(finger_states['thumb'])} I:{int(finger_states['index'])} M:{int(finger_states['middle'])} R:{int(finger_states['ring'])} P:{int(finger_states['pinky'])}"
            cv2.putText(
                overlay,
                finger_text,
                (10, debug_start_y + 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 255),
                1,
            )

            count_text = (
                f"Count: {gesture_info['finger_count']} -> {gesture.value.upper()}"
            )
            cv2.putText(
                overlay,
                count_text,
                (10, debug_start_y + 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (255, 255, 0),
                1,
            )

        # Audio engine info
        audio_info = self.audio_engine.get_audio_info()
        cv2.putText(
            overlay,
            f"Audio Callbacks: {audio_info['callback_count']}",
            (10, debug_start_y + 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            UI_COLORS["text"],
            1,
        )

    def _update_fps_counter(self):
        """Update FPS calculation."""
        self.fps_counter += 1
        current_time = time.time()

        if current_time - self.fps_start_time >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.fps_start_time)
            self.fps_counter = 0
            self.fps_start_time = current_time

    def _reset_calibration(self):
        """Reset spatial mapping calibration for both hands."""
        self.spatial_mapper.reset_calibration("both")
        print("Calibration reset - please move both hands around the frame")

    def _cleanup(self):
        """Clean up resources."""
        print("\nShutting down...")

        self.running = False

        # Stop audio engine
        self.audio_engine.stop()

        # Release video capture
        if self.cap:
            self.cap.release()

        # Close all windows
        cv2.destroyAllWindows()

        print("Cleanup complete")


def main():
    """Main entry point."""
    print("Hybrid Hand Tracking Music System")
    print("=================================")

    app = HybridHandMusicApp()

    try:
        app.run()
    except Exception as e:
        print(f"Application error: {e}")
        import traceback

        traceback.print_exc()
    finally:
        app._cleanup()


if __name__ == "__main__":
    main()
