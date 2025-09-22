"""
Configuration settings for the hybrid hand tracking music app.
"""

import numpy as np
from enum import Enum


class GestureMode(Enum):
    IDLE = "idle"
    MUTED = "muted"  # 0 fingers - silence
    MAJOR = "major"  # 1 finger - major chord
    MINOR = "minor"  # 2 fingers - minor chord
    AUGMENTED = "augmented"  # 3 fingers - augmented chord
    DIMINISHED = "diminished"  # 4 fingers - diminished chord
    SUSPENDED = "suspended"  # 5 fingers - suspended chord


# MediaPipe Configuration
MEDIAPIPE_CONFIG = {
    "model_complexity": 1,
    "min_detection_confidence": 0.8,
    "min_tracking_confidence": 0.7,
    "max_num_hands": 2,  # Enable dual-hand detection
}

# Essential landmark indices
LANDMARKS = {
    "WRIST": 0,
    "THUMB_TIP": 4,
    "THUMB_MCP": 3,
    "INDEX_TIP": 8,
    "INDEX_MCP": 5,
    "MIDDLE_TIP": 12,
    "MIDDLE_MCP": 9,
    "RING_TIP": 16,
    "RING_MCP": 13,
    "PINKY_TIP": 20,
    "PINKY_MCP": 17,
}

# Audio Configuration
AUDIO_CONFIG = {
    "sample_rate": 44100,
    "buffer_size": 1024,
    "channels": 1,
    "dtype": np.float32,
}

# Frequency mapping parameters - One octave from A4 to A5
FREQUENCY_CONFIG = {
    "min_freq": 440.0,  # Hz - A4 (bottom of frame)
    "max_freq": 880.0,  # Hz - A5 (top of frame) - exactly one octave
    "base_freq": 440.0,  # Hz - A4 reference
    "fine_mode_sensitivity": 0.5,
    "octave_multiplier": 2.0,
}

# Volume mapping parameters
VOLUME_CONFIG = {
    "min_volume": 0.0,
    "max_volume": 1.0,
    "threshold": 0.05,  # Minimum audible level
    "mute_distance_threshold": 0.02,  # Very small hand = muted
}

# House Music Chord Configuration - Extended chords with 7th and 9th intervals
CHORD_CONFIG = {
    "major": {
        "intervals": [1.0, 1.25, 1.5, 1.88],  # Root, Major 3rd, Perfect 5th, Major 7th
        "levels": [1.0, 0.6, 0.5, 0.4],
        "name": "Maj7",
    },
    "minor": {
        "intervals": [1.0, 1.2, 1.5, 1.78],  # Root, Minor 3rd, Perfect 5th, Minor 7th
        "levels": [1.0, 0.7, 0.6, 0.5],
        "name": "m7",
    },
    "augmented": {
        "intervals": [1.0, 1.25, 1.5, 1.78, 2.25],  # Root, M3, P5, m7, 9th (Dominant 9th)
        "levels": [1.0, 0.6, 0.5, 0.4, 0.3],
        "name": "9th",
    },
    "diminished": {
        "intervals": [1.0, 1.2, 1.5, 1.78, 2.37],  # Root, m3, P5, m7, m9 (Minor 9th)
        "levels": [1.0, 0.7, 0.6, 0.5, 0.4],
        "name": "m9",
    },
    "suspended": {
        "intervals": [1.0, 1.125, 1.5],  # Root, Major 2nd, Perfect 5th (Sus2)
        "levels": [1.0, 0.6, 0.7],
        "name": "Sus2",
    },
}

# Arpeggiator Configuration
ARPEGGIATOR_CONFIG = {
    "min_speed_bpm": 60,  # Slowest arpeggiation speed
    "max_speed_bpm": 300,  # Fastest arpeggiation speed
    "crossfade_time_ms": 50,  # Smooth transitions between notes
    "patterns": {
        "none": {
            "sequence": [0, 1, 2, 3],
            "name": "Full Chord",
        },  # 0 fingers - play full chord
        "up": {"sequence": [0, 1, 2, 3], "name": "Up House"},  # 1 finger - ascending house arp
        "down": {
            "sequence": [3, 2, 1, 0],
            "name": "Down House",
        },  # 2 fingers - descending house arp
        "up_down": {
            "sequence": [0, 1, 2, 3, 2, 1],
            "name": "House Wave",
        },  # 3 fingers - up then down house style
        "broken": {
            "sequence": [0, 2, 1, 3],
            "name": "Deep House",
        },  # 4 fingers - broken house pattern (root, 5th, 3rd, 7th)
        "complex": {
            "sequence": [0, 1, 3, 2, 1, 0],
            "name": "Progressive",
        },  # 5 fingers - progressive house pattern
    },
    "default_pattern": "none",
}

# Gesture detection thresholds
GESTURE_CONFIG = {
    "finger_extension_threshold": 0.8,  # Minimum distance for extended finger
    "gesture_stability_frames": 5,  # Frames to confirm gesture change (reduced for responsiveness)
    "gesture_confidence_threshold": 0.6,  # Minimum confidence for gesture change (reduced for responsiveness)
}

# Smoothing parameters
SMOOTHING_CONFIG = {
    "position_alpha": 0.7,  # Exponential smoothing for position
    "frequency_alpha": 0.8,  # Exponential smoothing for frequency
    "volume_alpha": 0.6,  # Exponential smoothing for volume
}

# Video configuration
VIDEO_CONFIG = {"width": 1280, "height": 720, "fps": 30, "flip_horizontal": True}

# Calibration settings
CALIBRATION_CONFIG = {
    "auto_calibrate": True,
    "calibration_frames": 90,  # 3 seconds at 30 FPS
    "min_hand_size": 0.05,  # Minimum hand bounding box area
    "max_hand_size": 0.8,  # Maximum hand bounding box area
}

# UI colors (BGR format for OpenCV)
UI_COLORS = {
    "background": (0, 0, 0),
    "text": (255, 255, 255),
    "landmarks": (0, 255, 0),
    "connections": (255, 0, 0),
    "gesture_indicator": {
        GestureMode.IDLE: (128, 128, 128),
        GestureMode.MUTED: (0, 0, 255),  # Blue - silence
        GestureMode.MAJOR: (0, 255, 0),  # Green - major chord
        GestureMode.MINOR: (0, 255, 255),  # Cyan - minor chord
        GestureMode.AUGMENTED: (255, 0, 255),  # Magenta - augmented chord
        GestureMode.DIMINISHED: (255, 128, 0),  # Orange - diminished chord
        GestureMode.SUSPENDED: (255, 255, 0),  # Yellow - suspended chord
    },
}

# Performance monitoring
PERFORMANCE_CONFIG = {
    "target_fps": 30,
    "max_audio_latency_ms": 50,
    "max_gesture_response_ms": 100,
    "frequency_stability_hz": 2,
}
