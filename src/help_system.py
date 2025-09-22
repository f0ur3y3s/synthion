"""
Interactive help system and tutorial for the hybrid hand music app.
"""

import cv2
import numpy as np
import time
from typing import Dict, List, Tuple, Optional
from enum import Enum
from config import GestureMode, UI_COLORS


class HelpMode(Enum):
    HIDDEN = "hidden"
    QUICK_HELP = "quick_help"
    TUTORIAL = "tutorial"
    GESTURE_DEMO = "gesture_demo"
    TROUBLESHOOTING = "troubleshooting"


class TutorialStep(Enum):
    WELCOME = "welcome"
    BASIC_PITCH = "basic_pitch"
    VOLUME_CONTROL = "volume_control"
    GESTURE_MODES = "gesture_modes"
    SIMPLE_MELODY = "simple_melody"
    COMPLETE = "complete"


class HelpSystem:
    """Interactive help and tutorial system."""

    def __init__(self):
        self.help_mode = HelpMode.HIDDEN
        self.tutorial_step = TutorialStep.WELCOME
        self.tutorial_step_start_time = None
        self.show_gesture_overlay = False

        # Tutorial state tracking
        self.tutorial_progress = {}
        self.current_instruction = ""
        self.instruction_timeout = 10.0  # seconds

        # Help text content
        self.help_texts = self._initialize_help_texts()
        self.tutorial_instructions = self._initialize_tutorial_instructions()

    def _initialize_help_texts(self) -> Dict[str, List[str]]:
        """Initialize help text content."""
        return {
            "quick_help": [
                "HAND MUSIC CONTROLLER - QUICK HELP",
                "",
                "0 FINGERS: Muted (silence)",
                "1 FINGER: Major chord",
                "2 FINGERS: Minor chord",
                "3 FINGERS: Augmented chord",
                "4 FINGERS: Diminished chord",
                "5 FINGERS: Suspended chord",
                "",
                "Hand height = Pitch (A4-A5 octave)",
                "Hand distance = Volume (close/far)",
                "",
                "KEYS: H=Help T=Tutorial ESC=Quit",
            ],
            "troubleshooting": [
                "TROUBLESHOOTING GUIDE",
                "",
                "Hand not detected:",
                "   • Check lighting (face a window)",
                "   • Remove rings/gloves",
                "   • Keep hand flat and visible",
                "",
                "No sound:",
                "   • Use open hand gesture",
                "   • Move hand closer to camera",
                "   • Check audio settings",
                "",
                "Pitch not changing:",
                "   • Move whole hand up/down",
                "   • Ensure open hand mode",
                "   • Try recalibrating (R key)",
                "",
                "Press H to return to help menu",
            ],
        }

    def _initialize_tutorial_instructions(self) -> Dict[TutorialStep, Dict]:
        """Initialize tutorial step instructions."""
        return {
            TutorialStep.WELCOME: {
                "title": "Welcome to Hand Chord Music!",
                "instructions": [
                    "Control musical chords with finger counting!",
                    "",
                    "Setup tips:",
                    "• Position yourself 2-3 feet from camera",
                    "• Use good lighting (face a window)",
                    "• Clear background behind you",
                    "",
                    "Hold up 1 finger to start with a MAJOR chord",
                ],
                "required_gesture": GestureMode.MAJOR,
                "duration": 5.0,
            },
            TutorialStep.BASIC_PITCH: {
                "title": "Exercise 1: Chord Pitch Control",
                "instructions": [
                    "Hand height controls chord pitch:",
                    "• Higher hand = Higher pitched chord",
                    "• Lower hand = Lower pitched chord",
                    "",
                    "Try this:",
                    "1. Hold up 1 finger (Major chord)",
                    "2. Start in the middle of the screen",
                    "3. Slowly move your hand UP and DOWN",
                    "",
                    "Listen to the major chord pitch change!",
                ],
                "required_gesture": GestureMode.MAJOR,
                "duration": 15.0,
            },
            TutorialStep.VOLUME_CONTROL: {
                "title": "Exercise 2: Volume Control",
                "instructions": [
                    "Hand distance controls volume:",
                    "• Closer to camera = Louder",
                    "• Farther from camera = Quieter",
                    "",
                    "Try this:",
                    "1. Keep 1 finger up (Major chord)",
                    "2. Keep hand at middle height",
                    "3. Slowly PULL BACK your hand",
                    "4. Then PUSH FORWARD again",
                    "",
                    "Notice how chord volume changes with distance!",
                ],
                "required_gesture": GestureMode.MAJOR,
                "duration": 15.0,
            },
            TutorialStep.GESTURE_MODES: {
                "title": "Exercise 3: Chord Types",
                "instructions": [
                    "Try each chord type by counting fingers:",
                    "",
                    "0 FINGERS - Silence",
                    "1 FINGER - Major chord (happy)",
                    "2 FINGERS - Minor chord (sad)",
                    "3 FINGERS - Augmented chord (tense)",
                    "4 FINGERS - Diminished chord (dark)",
                    "5 FINGERS - Suspended chord (floating)",
                    "",
                    "Hold each count clearly for 2 seconds.",
                    "Listen to the different chord qualities!",
                ],
                "required_gesture": None,  # Any gesture changes
                "duration": 25.0,
            },
            TutorialStep.SIMPLE_MELODY: {
                "title": "Exercise 4: Chord Progression",
                "instructions": [
                    "Create your first chord progression:",
                    "",
                    "1. Start with 0 FINGERS (silence)",
                    "2. 1 FINGER at bottom (low major chord)",
                    "3. Slowly glide UP while moving CLOSER",
                    "4. Try 2 FINGERS (minor) at the top",
                    "5. Back to 0 FINGERS to end",
                    "",
                    "Experiment with different chord types!",
                ],
                "required_gesture": None,
                "duration": 25.0,
            },
            TutorialStep.COMPLETE: {
                "title": "Tutorial Complete! 🎉",
                "instructions": [
                    "Congratulations! You've learned the basics.",
                    "",
                    "Remember:",
                    "• Smooth movements work best",
                    "• Practice makes perfect",
                    "• Experiment and have fun!",
                    "",
                    "Press H anytime for help",
                    "Press T to restart tutorial",
                    "",
                    "Now go make some beautiful music! 🎵",
                ],
                "required_gesture": None,
                "duration": 10.0,
            },
        }

    def toggle_help_mode(self, mode: Optional[HelpMode] = None):
        """Toggle help mode or set specific mode."""
        if mode is None:
            # Cycle through help modes
            modes = [HelpMode.HIDDEN, HelpMode.QUICK_HELP, HelpMode.GESTURE_DEMO]
            current_index = modes.index(self.help_mode)
            self.help_mode = modes[(current_index + 1) % len(modes)]
        else:
            self.help_mode = mode

    def start_tutorial(self):
        """Start the interactive tutorial."""
        self.help_mode = HelpMode.TUTORIAL
        self.tutorial_step = TutorialStep.WELCOME
        self.tutorial_step_start_time = time.time()
        self.tutorial_progress = {}

    def update_tutorial(
        self, current_gesture: GestureMode, gesture_confidence: float, timestamp: float
    ) -> bool:
        """
        Update tutorial progress based on user actions.
        Returns True if tutorial step should advance.
        """
        if self.help_mode != HelpMode.TUTORIAL:
            return False

        if self.tutorial_step_start_time is None:
            self.tutorial_step_start_time = timestamp

        current_step_info = self.tutorial_instructions[self.tutorial_step]
        time_in_step = timestamp - self.tutorial_step_start_time

        # Check if step requirements are met
        step_complete = False

        if self.tutorial_step == TutorialStep.WELCOME:
            # Need open hand gesture to continue
            if current_gesture == GestureMode.MAJOR and gesture_confidence > 0.7:
                step_complete = True

        elif self.tutorial_step == TutorialStep.BASIC_PITCH:
            # Track vertical hand movement
            step_complete = time_in_step > 10.0  # Give them time to practice

        elif self.tutorial_step == TutorialStep.VOLUME_CONTROL:
            # Track distance changes
            step_complete = time_in_step > 10.0

        elif self.tutorial_step == TutorialStep.GESTURE_MODES:
            # Track different gesture attempts
            if current_gesture != GestureMode.IDLE:
                self.tutorial_progress[current_gesture] = True
            # Complete when they've tried multiple gestures
            unique_gestures = len(self.tutorial_progress)
            step_complete = unique_gestures >= 3 or time_in_step > 15.0

        elif self.tutorial_step == TutorialStep.SIMPLE_MELODY:
            # Free practice time
            step_complete = time_in_step > 20.0

        elif self.tutorial_step == TutorialStep.COMPLETE:
            # Auto-advance after showing completion
            if time_in_step > 8.0:
                self.help_mode = HelpMode.HIDDEN
                return True

        # Auto-advance on timeout
        max_duration = current_step_info.get("duration", 30.0)
        if time_in_step > max_duration:
            step_complete = True

        if step_complete:
            self._advance_tutorial_step()
            return True

        return False

    def _advance_tutorial_step(self):
        """Advance to next tutorial step."""
        steps = list(TutorialStep)
        current_index = steps.index(self.tutorial_step)

        if current_index < len(steps) - 1:
            self.tutorial_step = steps[current_index + 1]
            self.tutorial_step_start_time = time.time()
            self.tutorial_progress = {}

    def draw_help_overlay(
        self,
        frame: np.ndarray,
        current_gesture: GestureMode,
        audio_params: Dict,
        performance_monitor=None,
    ) -> np.ndarray:
        """Draw help overlay on frame based on current help mode."""
        overlay = frame.copy()
        height, width = frame.shape[:2]

        if self.help_mode == HelpMode.HIDDEN:
            return overlay

        # Create semi-transparent background
        bg_overlay = overlay.copy()

        if self.help_mode == HelpMode.QUICK_HELP:
            self._draw_quick_help(bg_overlay, width, height)

        elif self.help_mode == HelpMode.TUTORIAL:
            self._draw_tutorial_overlay(
                bg_overlay, width, height, current_gesture, audio_params
            )

        elif self.help_mode == HelpMode.GESTURE_DEMO:
            self._draw_gesture_demo(bg_overlay, width, height, current_gesture)

        elif self.help_mode == HelpMode.TROUBLESHOOTING:
            self._draw_troubleshooting(bg_overlay, width, height, performance_monitor)

        # Blend with original frame
        cv2.addWeighted(overlay, 0.3, bg_overlay, 0.7, 0, overlay)

        return overlay

    def _draw_quick_help(self, overlay: np.ndarray, width: int, height: int):
        """Draw quick help overlay."""
        # Dark background box
        cv2.rectangle(overlay, (50, 50), (width - 50, height - 50), (0, 0, 0), -1)
        cv2.rectangle(
            overlay, (50, 50), (width - 50, height - 50), UI_COLORS["text"], 2
        )

        # Draw help text
        lines = self.help_texts["quick_help"]
        y_start = 80
        line_height = 25

        for i, line in enumerate(lines):
            y_pos = y_start + i * line_height
            if line.startswith("HAND MUSIC"):
                # Title
                cv2.putText(
                    overlay,
                    line,
                    (60, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2,
                )
            elif line.startswith(("🖐️", "👆", "✌️", "👍", "✊")):
                # Gesture lines
                cv2.putText(
                    overlay,
                    line,
                    (60, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                )
            elif line.startswith(("📍", "📏")):
                # Control lines
                cv2.putText(
                    overlay,
                    line,
                    (60, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 0),
                    1,
                )
            elif line.startswith("KEYS"):
                # Keyboard shortcuts
                cv2.putText(
                    overlay,
                    line,
                    (60, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 255),
                    1,
                )
            else:
                # Regular text
                cv2.putText(
                    overlay,
                    line,
                    (60, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    UI_COLORS["text"],
                    1,
                )

    def _draw_tutorial_overlay(
        self,
        overlay: np.ndarray,
        width: int,
        height: int,
        current_gesture: GestureMode,
        audio_params: Dict,
    ):
        """Draw tutorial overlay with current step."""
        step_info = self.tutorial_instructions[self.tutorial_step]

        # Background box
        box_height = 300
        cv2.rectangle(
            overlay,
            (30, height - box_height - 30),
            (width - 30, height - 30),
            (0, 0, 0),
            -1,
        )
        cv2.rectangle(
            overlay,
            (30, height - box_height - 30),
            (width - 30, height - 30),
            (0, 255, 255),
            2,
        )

        # Title
        title_y = height - box_height - 5
        cv2.putText(
            overlay,
            step_info["title"],
            (40, title_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
        )

        # Instructions
        instructions = step_info["instructions"]
        y_start = title_y + 35
        line_height = 20

        for i, line in enumerate(instructions):
            y_pos = y_start + i * line_height
            if y_pos > height - 50:  # Don't draw outside box
                break

            color = UI_COLORS["text"]
            if line.startswith(("👆", "✌️", "👍", "✊", "🖐️")):
                color = (0, 255, 0)
            elif line.startswith(("•", "1.", "2.", "3.", "4.", "5.")):
                color = (255, 255, 0)

            cv2.putText(
                overlay, line, (50, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1
            )

        # Progress indicator
        if self.tutorial_step_start_time:
            time_in_step = time.time() - self.tutorial_step_start_time
            max_time = step_info.get("duration", 30.0)
            progress = min(1.0, time_in_step / max_time)

            # Progress bar
            bar_width = width - 100
            bar_x = 50
            bar_y = height - 45
            cv2.rectangle(
                overlay,
                (bar_x, bar_y),
                (bar_x + bar_width, bar_y + 10),
                (100, 100, 100),
                -1,
            )
            cv2.rectangle(
                overlay,
                (bar_x, bar_y),
                (bar_x + int(bar_width * progress), bar_y + 10),
                (0, 255, 0),
                -1,
            )

    def _draw_gesture_demo(
        self, overlay: np.ndarray, width: int, height: int, current_gesture: GestureMode
    ):
        """Draw gesture demonstration overlay."""
        # Show current gesture and what it does
        gesture_info = {
            GestureMode.MUTED: ("✊ 0 FINGERS", "Muted (silence)"),
            GestureMode.MAJOR: ("👆 1 FINGER", "Major chord"),
            GestureMode.MINOR: ("✌️ 2 FINGERS", "Minor chord"),
            GestureMode.AUGMENTED: ("🤟 3 FINGERS", "Augmented chord"),
            GestureMode.DIMINISHED: ("🖐️ 4 FINGERS", "Diminished chord"),
            GestureMode.SUSPENDED: ("🖐️ 5 FINGERS", "Suspended chord"),
            GestureMode.IDLE: ("❓ NO HAND", "No hand detected"),
        }

        # Current gesture display
        gesture_text, description = gesture_info.get(current_gesture, ("Unknown", ""))

        # Box for current gesture
        cv2.rectangle(overlay, (width - 300, 50), (width - 20, 150), (0, 0, 0), -1)
        cv2.rectangle(
            overlay,
            (width - 300, 50),
            (width - 20, 150),
            UI_COLORS["gesture_indicator"].get(current_gesture, UI_COLORS["text"]),
            2,
        )

        cv2.putText(
            overlay,
            "CURRENT GESTURE:",
            (width - 290, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            UI_COLORS["text"],
            1,
        )
        cv2.putText(
            overlay,
            gesture_text,
            (width - 290, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
        cv2.putText(
            overlay,
            description,
            (width - 290, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            UI_COLORS["text"],
            1,
        )

    def _draw_troubleshooting(
        self, overlay: np.ndarray, width: int, height: int, performance_monitor=None
    ):
        """Draw troubleshooting guide with real-time performance feedback."""
        cv2.rectangle(overlay, (50, 50), (width - 50, height - 50), (0, 0, 0), -1)
        cv2.rectangle(
            overlay, (50, 50), (width - 50, height - 50), UI_COLORS["text"], 2
        )

        y_pos = 80

        # Title
        cv2.putText(
            overlay,
            "TROUBLESHOOTING & PERFORMANCE",
            (60, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )
        y_pos += 40

        # Real-time performance feedback if available
        if performance_monitor:
            perf_summary = performance_monitor.get_performance_summary()
            current_issues = performance_monitor.get_current_issues()
            recommendations = performance_monitor.get_recommendations()

            # Performance status
            status_color = {
                "excellent": (0, 255, 0),
                "good": (0, 255, 255),
                "fair": (0, 165, 255),
                "poor": (0, 0, 255),
            }.get(perf_summary["status"], UI_COLORS["text"])

            cv2.putText(
                overlay,
                f"System Status: {perf_summary['status'].upper()}",
                (60, y_pos),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                status_color,
                2,
            )
            y_pos += 30

            # Current issues
            if current_issues:
                cv2.putText(
                    overlay,
                    f"Active Issues ({len(current_issues)}):",
                    (60, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    1,
                )
                y_pos += 25

                for issue in current_issues[:3]:  # Show max 3 issues
                    severity_color = {
                        "high": (0, 0, 255),
                        "medium": (0, 165, 255),
                        "low": (255, 255, 0),
                    }.get(issue.severity, UI_COLORS["text"])
                    cv2.putText(
                        overlay,
                        f"• {issue.message}",
                        (70, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        severity_color,
                        1,
                    )
                    y_pos += 20
                y_pos += 10

            # Recommendations
            if recommendations:
                cv2.putText(
                    overlay,
                    "Recommendations:",
                    (60, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                )
                y_pos += 25

                for rec in recommendations[:4]:  # Show max 4 recommendations
                    cv2.putText(
                        overlay,
                        f"• {rec}",
                        (70, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (255, 255, 0),
                        1,
                    )
                    y_pos += 20
                y_pos += 10

        # Fallback to static troubleshooting if no performance monitor
        else:
            lines = self.help_texts["troubleshooting"]
            for i, line in enumerate(lines[2:]):  # Skip title lines
                if y_pos > height - 100:  # Don't draw outside box
                    break

                color = UI_COLORS["text"]
                if line.startswith(("🚫", "🔇", "🎵")):
                    color = (0, 0, 255)
                    font_size = 0.5
                    thickness = 1
                elif line.startswith("   •"):
                    color = (255, 255, 0)
                    font_size = 0.4
                    thickness = 1
                else:
                    font_size = 0.5
                    thickness = 1

                cv2.putText(
                    overlay,
                    line,
                    (60, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    font_size,
                    color,
                    thickness,
                )
                y_pos += 22

    def handle_keypress(self, key: int) -> bool:
        """
        Handle help system keypress events.
        Returns True if key was handled, False otherwise.
        """
        if key == ord("h") or key == ord("H"):
            # Toggle help mode
            if self.help_mode == HelpMode.HIDDEN:
                self.help_mode = HelpMode.QUICK_HELP
            elif self.help_mode == HelpMode.QUICK_HELP:
                self.help_mode = HelpMode.GESTURE_DEMO
            elif self.help_mode == HelpMode.GESTURE_DEMO:
                self.help_mode = HelpMode.TROUBLESHOOTING
            else:
                self.help_mode = HelpMode.HIDDEN
            return True

        elif key == ord("t") or key == ord("T"):
            # Start tutorial
            self.start_tutorial()
            return True

        elif key == ord("g") or key == ord("G"):
            # Toggle gesture demo
            if self.help_mode == HelpMode.GESTURE_DEMO:
                self.help_mode = HelpMode.HIDDEN
            else:
                self.help_mode = HelpMode.GESTURE_DEMO
            return True

        return False

    def get_current_help_status(self) -> Dict:
        """Get current help system status for debugging."""
        return {
            "help_mode": self.help_mode.value,
            "tutorial_step": self.tutorial_step.value
            if self.help_mode == HelpMode.TUTORIAL
            else None,
            "tutorial_progress": self.tutorial_progress,
            "step_start_time": self.tutorial_step_start_time,
        }
