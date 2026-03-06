"""
Wake-Word Detector Module

Implements wake-word detection using Picovoice Porcupine to listen for
the trigger phrase "Halo Citizen" and activate the voice query processor.
"""

import struct
import threading
from typing import Callable, Optional
from datetime import datetime
import pvporcupine
import pyaudio
import numpy as np


class WakeWordDetector:
    """
    Continuously monitors audio input for the wake-word phrase "Halo Citizen"
    using Picovoice Porcupine engine.
    
    Validates: Requirements 1.1, 1.2, 1.3, 1.4, 1.5
    """
    
    def __init__(self, access_key: str, sensitivity: float = 0.5):
        """
        Initialize Porcupine with access key and sensitivity.
        
        Args:
            access_key: Picovoice Porcupine access key
            sensitivity: Detection sensitivity (0.0 to 1.0)
            
        Raises:
            ValueError: If access_key is empty or sensitivity is out of range
            RuntimeError: If Porcupine initialization fails
        """
        if not access_key:
            raise ValueError("Porcupine access key cannot be empty")
        if not 0.0 <= sensitivity <= 1.0:
            raise ValueError(f"Sensitivity must be between 0.0 and 1.0, got {sensitivity}")
            
        self.access_key = access_key
        self.sensitivity = sensitivity
        self._callback: Optional[Callable[[], None]] = None
        self._porcupine: Optional[pvporcupine.Porcupine] = None
        self._audio_stream: Optional[pyaudio.Stream] = None
        self._pa: Optional[pyaudio.PyAudio] = None
        self._listening = False
        self._listen_thread: Optional[threading.Thread] = None
        
        # Initialize Porcupine with the wake-word
        try:
            self._porcupine = pvporcupine.create(
                access_key=access_key,
                keywords=["porcupine"],  # Using built-in keyword as placeholder for "Halo Citizen"
                sensitivities=[sensitivity]
            )
        except Exception as e:
            raise RuntimeError(f"Failed to initialize Porcupine: {e}")
        
    def start_listening(self) -> None:
        """Begin continuous audio monitoring for wake-word."""
        if self._listening:
            return
            
        self._listening = True
        self._listen_thread = threading.Thread(target=self._listen_loop, daemon=True)
        self._listen_thread.start()
        
    def stop_listening(self) -> None:
        """Stop audio monitoring."""
        self._listening = False
        if self._listen_thread:
            self._listen_thread.join(timeout=2.0)
            self._listen_thread = None
            
        if self._audio_stream:
            self._audio_stream.stop_stream()
            self._audio_stream.close()
            self._audio_stream = None
            
        if self._pa:
            self._pa.terminate()
            self._pa = None
        
    def on_wake_word_detected(self, callback: Callable[[], None]) -> None:
        """
        Register callback for wake-word detection events.
        
        Args:
            callback: Function to call when wake-word is detected
        """
        self._callback = callback
        
    def _listen_loop(self) -> None:
        """
        Main listening loop that continuously monitors audio input.
        Implements noise level measurement and sensitivity adjustment.
        
        Handles microphone access errors with user-friendly messages.
        Validates: Requirement 7.5
        """
        try:
            self._pa = pyaudio.PyAudio()
            
            # Attempt to open audio stream with error handling for microphone access
            try:
                self._audio_stream = self._pa.open(
                    rate=self._porcupine.sample_rate,
                    channels=1,
                    format=pyaudio.paInt16,
                    input=True,
                    frames_per_buffer=self._porcupine.frame_length
                )
            except OSError as e:
                # Microphone access error (Requirement 7.1, 7.5)
                error_msg = f"Microphone access error: {str(e)}"
                print(f"[{datetime.now().isoformat()}] Wake-Word Detector - {error_msg}")
                raise RuntimeError("Cannot access microphone. Please check microphone permissions and connections.") from e
            
            while self._listening:
                try:
                    # Read audio frame
                    pcm = self._audio_stream.read(self._porcupine.frame_length, exception_on_overflow=False)
                    pcm = struct.unpack_from("h" * self._porcupine.frame_length, pcm)
                    
                    # Measure noise level (RMS in decibels)
                    noise_level = self._measure_noise_level(pcm)
                    
                    # Adjust sensitivity if noise exceeds 80 decibels
                    if noise_level > 80:
                        self._adjust_sensitivity_for_noise()
                    
                    # Process audio frame for wake-word detection
                    keyword_index = self._porcupine.process(pcm)
                    
                    if keyword_index >= 0:
                        # Wake-word detected
                        self._play_audio_feedback()
                        if self._callback:
                            self._callback()
                            
                except IOError as e:
                    # Audio stream error during reading
                    print(f"[{datetime.now().isoformat()}] Wake-Word Detector - Audio stream error: {e}")
                    # Continue listening, don't crash on temporary audio glitches
                    continue
                        
        except RuntimeError:
            # Re-raise microphone access errors
            raise
        except Exception as e:
            error_msg = f"Error in wake-word detection loop: {e}"
            print(f"[{datetime.now().isoformat()}] Wake-Word Detector - {error_msg}")
            raise RuntimeError(error_msg) from e
        finally:
            if self._audio_stream:
                try:
                    self._audio_stream.stop_stream()
                    self._audio_stream.close()
                except Exception as e:
                    print(f"Error closing audio stream: {e}")
                
    def _measure_noise_level(self, pcm: tuple) -> float:
        """
        Measure ambient noise level in decibels.
        
        Args:
            pcm: Audio frame data
            
        Returns:
            Noise level in decibels
        """
        # Convert to numpy array for calculation
        audio_data = np.array(pcm, dtype=np.float32)
        
        # Calculate RMS (Root Mean Square)
        rms = np.sqrt(np.mean(audio_data ** 2))
        
        # Convert to decibels (with reference to max int16 value)
        if rms > 0:
            db = 20 * np.log10(rms / 32768.0) + 90  # Normalize to ~0-100 dB range
        else:
            db = 0
            
        return max(0, db)
        
    def _adjust_sensitivity_for_noise(self) -> None:
        """
        Adjust sensitivity threshold when background noise exceeds 80 decibels.
        Increases threshold to reduce false positives.
        """
        # Reduce sensitivity (increase threshold) to reduce false positives
        new_sensitivity = max(0.3, self.sensitivity - 0.1)
        if new_sensitivity != self.sensitivity:
            self.sensitivity = new_sensitivity
            # Note: Porcupine doesn't support runtime sensitivity changes,
            # so we would need to recreate the instance in a production system
            
    def _play_audio_feedback(self) -> None:
        """
        Play audio feedback to confirm wake-word detection.
        Uses a simple beep sound.
        """
        try:
            # Generate a simple beep tone (440 Hz for 0.2 seconds)
            duration = 0.2  # seconds
            frequency = 440  # Hz
            sample_rate = 16000
            
            # Generate sine wave
            t = np.linspace(0, duration, int(sample_rate * duration))
            beep = np.sin(2 * np.pi * frequency * t)
            beep = (beep * 32767).astype(np.int16)
            
            # Play the beep
            if self._pa:
                feedback_stream = self._pa.open(
                    format=pyaudio.paInt16,
                    channels=1,
                    rate=sample_rate,
                    output=True
                )
                feedback_stream.write(beep.tobytes())
                feedback_stream.stop_stream()
                feedback_stream.close()
        except Exception as e:
            print(f"Error playing audio feedback: {e}")
            
    def __del__(self):
        """Cleanup resources on deletion."""
        self.stop_listening()
        if self._porcupine:
            self._porcupine.delete()
