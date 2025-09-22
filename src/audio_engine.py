"""
Multi-mode sine wave audio generation engine for gesture-controlled music.
"""

import numpy as np
import sounddevice as sd
import threading
import time
from typing import Dict, Optional, Callable
from collections import deque
from config import (
    AUDIO_CONFIG,
    CHORD_CONFIG,
    GestureMode,
    SMOOTHING_CONFIG,
    ARPEGGIATOR_CONFIG,
)


class AudioEngine:
    """Real-time audio generation engine with multi-mode sine wave synthesis."""

    def __init__(self):
        self.sample_rate = AUDIO_CONFIG["sample_rate"]
        self.buffer_size = AUDIO_CONFIG["buffer_size"]
        self.channels = AUDIO_CONFIG["channels"]

        # Audio state
        self.is_playing = False
        self.current_frequency = 440.0
        self.current_volume = 0.0
        self.current_mode = GestureMode.IDLE

        # Rhythm gating parameters
        self.rhythm_active = True
        self.rhythm_volume = 1.0
        self.rhythm_chord_index = -1  # -1 = full chord, 0-4 = individual chord notes

        # Phase accumulator for continuous waveform
        self.phase = 0.0

        # Chord phase accumulators (up to 3 notes per chord)
        self.chord_phases = [0.0, 0.0, 0.0, 0.0, 0.0]  # Support 5-note house chords

        # Arpeggio phase accumulator
        self.arpeggio_phase = 0.0
        self.last_arpeggio_frequency = 0.0

        # Smoothing filters
        self.frequency_smoother = ExponentialSmoother(
            SMOOTHING_CONFIG["frequency_alpha"]
        )
        self.volume_smoother = ExponentialSmoother(SMOOTHING_CONFIG["volume_alpha"])

        # Audio stream
        self.stream = None
        self.audio_thread = None
        self.stop_audio = threading.Event()

        # Performance monitoring
        self.audio_callback_count = 0
        self.last_callback_time = 0

    def start(self):
        """Start the audio engine."""
        if self.is_playing:
            return

        self.stop_audio.clear()

        try:
            self.stream = sd.OutputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype=AUDIO_CONFIG["dtype"],
                blocksize=self.buffer_size,
                callback=self._audio_callback,
                latency="low",
            )
            self.stream.start()
            self.is_playing = True
            print(
                f"Audio engine started: {self.sample_rate}Hz, {self.buffer_size} samples"
            )

        except Exception as e:
            print(f"Failed to start audio engine: {e}")
            self.is_playing = False

    def stop(self):
        """Stop the audio engine."""
        if not self.is_playing:
            return

        self.stop_audio.set()
        self.is_playing = False

        if self.stream:
            self.stream.stop()
            self.stream.close()
            self.stream = None

        print("Audio engine stopped")

    def update_parameters(self, frequency: float, volume: float, mode: GestureMode):
        """
        Update audio parameters in real-time (legacy method for chord mode).

        Args:
            frequency: Target frequency in Hz
            volume: Target volume (0-1)
            mode: Current gesture mode
        """
        # Apply smoothing to prevent audio artifacts
        self.current_frequency = self.frequency_smoother.update(frequency)
        self.current_volume = self.volume_smoother.update(volume)
        self.current_mode = mode
        self.is_arpeggio_mode = False

    def update_dual_parameters(
        self,
        frequency: float,
        volume: float,
        mode: GestureMode,
        rhythm_active: bool = True,
        rhythm_volume: float = 1.0,
        rhythm_chord_index: int = -1,
    ):
        """
        Update audio parameters for house music arpeggiation.

        Args:
            frequency: Base frequency for chord
            volume: Base volume for chord
            mode: Current chord gesture mode
            rhythm_active: Whether rhythm gate is active
            rhythm_volume: Volume multiplier from arpeggiator
            rhythm_chord_index: Which chord note to play (-1 = full chord, 0-4 = individual notes)
        """
        # Update base parameters
        self.current_frequency = self.frequency_smoother.update(frequency)
        self.current_volume = self.volume_smoother.update(volume)
        self.current_mode = mode

        # Update rhythm gating parameters
        self.rhythm_active = rhythm_active
        self.rhythm_volume = rhythm_volume
        self.rhythm_chord_index = rhythm_chord_index

    def _audio_callback(self, outdata, frames, time, status):
        """Audio callback function called by sounddevice."""
        try:
            if status:
                print(f"Audio callback status: {status}")

            self.audio_callback_count += 1
            current_time = time.currentTime

            # Generate audio based on current mode (always chord-based now)
            if self.current_mode == GestureMode.MUTED or self.current_volume < 0.01:
                # Silent
                outdata[:] = 0.0
            else:
                # Generate rhythm-gated chord audio
                audio_data = self._generate_rhythm_gated_frame(frames)
                outdata[:] = audio_data.reshape(-1, 1)

            self.last_callback_time = current_time

        except Exception as e:
            # Fallback to silence on any error
            print(f"Audio callback error: {e}")
            outdata[:] = 0.0

    def _generate_audio_frame(self, frames: int) -> np.ndarray:
        """Generate audio frame based on current mode."""
        if (
            self.current_mode == GestureMode.MUTED
            or self.current_mode == GestureMode.IDLE
        ):
            return np.zeros(frames, dtype=AUDIO_CONFIG["dtype"])

        elif self.current_mode == GestureMode.MAJOR:
            return self._generate_chord_wave(frames, "major")

        elif self.current_mode == GestureMode.MINOR:
            return self._generate_chord_wave(frames, "minor")

        elif self.current_mode == GestureMode.AUGMENTED:
            return self._generate_chord_wave(frames, "augmented")

        elif self.current_mode == GestureMode.DIMINISHED:
            return self._generate_chord_wave(frames, "diminished")

        elif self.current_mode == GestureMode.SUSPENDED:
            return self._generate_chord_wave(frames, "suspended")

        else:  # Unknown mode
            return np.zeros(frames, dtype=AUDIO_CONFIG["dtype"])

    def _generate_chord_wave(self, frames: int, chord_type: str) -> np.ndarray:
        """Generate chord harmonies based on chord type."""
        if self.current_frequency <= 0 or self.current_volume <= 0:
            # Reset chord phases when silent
            self.chord_phases = [0.0, 0.0, 0.0, 0.0, 0.0]  # Support 5-note house chords
            return np.zeros(frames, dtype=AUDIO_CONFIG["dtype"])

        # Get chord configuration
        chord_config = CHORD_CONFIG.get(chord_type, CHORD_CONFIG["major"])
        intervals = chord_config["intervals"]
        levels = chord_config["levels"]

        # Initialize output
        output = np.zeros(frames, dtype=np.float64)

        # Generate each note in the chord
        for i, (interval, level) in enumerate(zip(intervals, levels)):
            if i >= len(self.chord_phases):
                break

            note_freq = self.current_frequency * interval
            # Ensure note doesn't exceed Nyquist frequency
            if note_freq > self.sample_rate / 2:
                continue

            note_volume = self.current_volume * level

            # Calculate phase increment for this note
            phase_increment = 2 * np.pi * note_freq / self.sample_rate
            # Generate square wave samples for this note
            phase_array = self.chord_phases[i] + np.arange(frames) * phase_increment
            normalized_phase = (phase_array / (2 * np.pi)) % 1.0
            note_samples = np.where(normalized_phase < 0.5, 1.0, -1.0) * note_volume

            # # Generate sawtooth samples for this note
            # phase_array = self.chord_phases[i] + np.arange(frames) * phase_increment
            # normalized_phase = (phase_array / (2 * np.pi)) % 1.0
            # note_samples = (2.0 * normalized_phase - 1.0) * note_volume

            # Add to output
            output += note_samples

            # Update phase for next frame
            self.chord_phases[i] = (self.chord_phases[i] + frames * phase_increment) % (
                2 * np.pi
            )

        # Normalize to prevent clipping
        output = np.clip(output, -0.95, 0.95)

        return output.astype(AUDIO_CONFIG["dtype"])

    def _generate_rhythm_gated_frame(self, frames: int) -> np.ndarray:
        """Generate rhythm-gated chord audio with arpeggiator timing."""
        if (
            self.current_mode == GestureMode.MUTED
            or self.current_mode == GestureMode.IDLE
        ):
            return np.zeros(frames, dtype=AUDIO_CONFIG["dtype"])

        elif self.current_mode == GestureMode.MAJOR:
            return self._generate_rhythm_chord_wave(frames, "major")

        elif self.current_mode == GestureMode.MINOR:
            return self._generate_rhythm_chord_wave(frames, "minor")

        elif self.current_mode == GestureMode.AUGMENTED:
            return self._generate_rhythm_chord_wave(frames, "augmented")

        elif self.current_mode == GestureMode.DIMINISHED:
            return self._generate_rhythm_chord_wave(frames, "diminished")

        elif self.current_mode == GestureMode.SUSPENDED:
            return self._generate_rhythm_chord_wave(frames, "suspended")

        else:  # Unknown mode
            return np.zeros(frames, dtype=AUDIO_CONFIG["dtype"])

    def _generate_rhythm_chord_wave(self, frames: int, chord_type: str) -> np.ndarray:
        """Generate chord with rhythm gating applied."""
        if self.current_frequency <= 0 or self.current_volume <= 0:
            # Reset chord phases when silent
            self.chord_phases = [0.0, 0.0, 0.0, 0.0, 0.0]  # Support 5-note house chords
            return np.zeros(frames, dtype=AUDIO_CONFIG["dtype"])

        # Get chord configuration
        chord_config = CHORD_CONFIG.get(chord_type, CHORD_CONFIG["major"])
        intervals = chord_config["intervals"]
        levels = chord_config["levels"]

        # Initialize output
        output = np.zeros(frames, dtype=np.float64)

        # Apply rhythm gating
        if not self.rhythm_active:
            return output.astype(AUDIO_CONFIG["dtype"])

        # Generate house chord with proper arpeggiation
        for i, (interval, level) in enumerate(zip(intervals, levels)):
            if i >= len(self.chord_phases):
                break

            note_freq = self.current_frequency * interval
            # Ensure note doesn't exceed Nyquist frequency
            if note_freq > self.sample_rate / 2:
                continue

            # Apply arpeggiation logic: play specific note or full chord
            if self.rhythm_chord_index >= 0:
                # Arpeggiation mode: only play the specified chord note
                if i != self.rhythm_chord_index:
                    continue  # Skip this note
                note_volume = self.current_volume * self.rhythm_volume  # Full volume for single note
            else:
                # Chord mode: play all notes with their relative levels
                note_volume = self.current_volume * level * self.rhythm_volume

            # Calculate phase increment for this note
            phase_increment = 2 * np.pi * note_freq / self.sample_rate
            # Generate square wave samples for this note
            phase_array = self.chord_phases[i] + np.arange(frames) * phase_increment
            normalized_phase = (phase_array / (2 * np.pi)) % 1.0
            note_samples = np.where(normalized_phase < 0.5, 1.0, -1.0) * note_volume

            # Add to output
            output += note_samples

            # Update phase for next frame
            self.chord_phases[i] = (self.chord_phases[i] + frames * phase_increment) % (
                2 * np.pi
            )

        # Normalize to prevent clipping
        output = np.clip(output, -0.95, 0.95)

        return output.astype(AUDIO_CONFIG["dtype"])

    def _generate_arpeggio_frame(self, frames: int) -> np.ndarray:
        """Generate single note audio for arpeggiation."""
        if self.arpeggio_frequency <= 0 or self.arpeggio_volume <= 0:
            # Reset arpeggio phase when silent
            self.arpeggio_phase = 0.0
            self.last_arpeggio_frequency = 0.0
            return np.zeros(frames, dtype=AUDIO_CONFIG["dtype"])

        # Reset phase when frequency changes to prevent pitch artifacts
        if abs(self.arpeggio_frequency - self.last_arpeggio_frequency) > 1.0:
            self.arpeggio_phase = 0.0
        self.last_arpeggio_frequency = self.arpeggio_frequency

        # Calculate phase increment
        phase_increment = 2 * np.pi * self.arpeggio_frequency / self.sample_rate

        # Generate samples with continuous phase
        phase_array = self.arpeggio_phase + np.arange(frames) * phase_increment

        # Generate sawtooth wave
        normalized_phase = (phase_array / (2 * np.pi)) % 1.0
        samples = (2.0 * normalized_phase - 1.0) * self.arpeggio_volume

        # Update phase for next frame
        self.arpeggio_phase = (self.arpeggio_phase + frames * phase_increment) % (
            2 * np.pi
        )

        # Apply gentle envelope to prevent clicks
        if len(samples) > 0:
            envelope_length = min(frames // 10, 50)  # Short envelope
            if envelope_length > 0:
                # Fade in
                samples[:envelope_length] *= np.linspace(0, 1, envelope_length)
                # Fade out (if needed for note transitions)
                # samples[-envelope_length:] *= np.linspace(1, 0, envelope_length)

        return samples.astype(AUDIO_CONFIG["dtype"])

    def get_audio_info(self) -> Dict[str, any]:
        """Get current audio engine status."""
        return {
            "is_playing": self.is_playing,
            "current_frequency": self.current_frequency,
            "current_volume": self.current_volume,
            "current_mode": self.current_mode.value,
            "rhythm_active": self.rhythm_active,
            "rhythm_volume": self.rhythm_volume,
            "rhythm_chord_index": self.rhythm_chord_index,
            "sample_rate": self.sample_rate,
            "buffer_size": self.buffer_size,
            "callback_count": self.audio_callback_count,
            "last_callback_time": self.last_callback_time,
        }

    def reset_smoothing(self):
        """Reset audio parameter smoothing filters."""
        self.frequency_smoother.reset()
        self.volume_smoother.reset()

    def set_master_volume(self, volume: float):
        """Set master volume scaling factor."""
        self.master_volume = np.clip(volume, 0.0, 1.0)

    def __del__(self):
        """Cleanup when audio engine is destroyed."""
        self.stop()


class ExponentialSmoother:
    """Exponential smoothing filter for audio parameters."""

    def __init__(self, alpha: float = 0.8):
        self.alpha = alpha
        self.value = None

    def update(self, new_value: float) -> float:
        """Update filter with new value."""
        if self.value is None:
            self.value = new_value
        else:
            self.value = self.alpha * new_value + (1 - self.alpha) * self.value
        return self.value

    def reset(self, initial_value: float = None):
        """Reset filter."""
        self.value = initial_value


class AudioLatencyMonitor:
    """Monitor audio latency and performance."""

    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.latency_samples = deque(maxlen=window_size)
        self.callback_intervals = deque(maxlen=window_size)
        self.last_callback_time = None

    def record_callback(
        self, callback_time: float, buffer_frames: int, sample_rate: int
    ):
        """Record audio callback timing."""
        current_time = time.time()

        if self.last_callback_time is not None:
            interval = current_time - self.last_callback_time
            self.callback_intervals.append(interval)

            # Calculate expected interval
            expected_interval = buffer_frames / sample_rate
            latency = abs(interval - expected_interval)
            self.latency_samples.append(latency)

        self.last_callback_time = current_time

    def get_latency_stats(self) -> Dict[str, float]:
        """Get latency statistics."""
        if not self.latency_samples:
            return {"avg_latency_ms": 0, "max_latency_ms": 0, "jitter_ms": 0}

        latencies = np.array(self.latency_samples) * 1000  # Convert to ms

        return {
            "avg_latency_ms": np.mean(latencies),
            "max_latency_ms": np.max(latencies),
            "jitter_ms": np.std(latencies),
        }
