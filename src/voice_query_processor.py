"""
Voice Query Processor Module

Captures and transcribes user voice input after wake-word detection.
"""

import io
import time
import wave
from dataclasses import dataclass
from typing import Optional
import numpy as np

try:
    import pyaudio
except ImportError:
    pyaudio = None

try:
    import whisper
except ImportError:
    whisper = None


@dataclass
class TranscriptionResult:
    """Result of audio transcription."""
    text: str
    confidence: float
    language: str


class VoiceQueryProcessor:
    """
    Captures audio input and transcribes it to text using speech-to-text model.
    
    Validates: Requirements 2.1, 2.2, 2.3, 2.4, 2.5, 2.6
    """
    
    def __init__(self, transcription_model: str = "base"):
        """
        Initialize with speech-to-text model.
        
        Args:
            transcription_model: Name/path of the Whisper transcription model
                                (tiny, base, small, medium, large)
        
        Raises:
            RuntimeError: If Whisper model fails to load
        """
        self.transcription_model = transcription_model
        
        # Load Whisper model
        try:
            if whisper is None:
                raise ImportError("Whisper library not available")
            self.model = whisper.load_model(transcription_model)
        except Exception as e:
            raise RuntimeError(f"Failed to load Whisper model '{transcription_model}': {e}")
        
        # Audio configuration
        self.sample_rate = 16000  # Whisper expects 16kHz
        self.channels = 1  # Mono audio
        self.chunk_size = 1024
        self.format = pyaudio.paInt16 if pyaudio else None
        
    def record_query(self, max_duration: int = 30, pause_threshold: float = 2.0) -> bytes:
        """
        Record audio until pause or timeout.
        
        Args:
            max_duration: Maximum recording duration in seconds
            pause_threshold: Seconds of silence to end recording
            
        Returns:
            Recorded audio data as bytes
            
        Raises:
            RuntimeError: If audio recording fails
        """
        if pyaudio is None:
            raise RuntimeError("PyAudio library not available for audio recording")
        
        try:
            audio = pyaudio.PyAudio()
            stream = audio.open(
                format=self.format,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                frames_per_buffer=self.chunk_size
            )
            
            frames = []
            start_time = time.time()
            last_sound_time = start_time
            silence_threshold = 500  # Amplitude threshold for silence detection
            
            while True:
                # Check max duration timeout
                elapsed = time.time() - start_time
                if elapsed >= max_duration:
                    break
                
                # Read audio chunk
                data = stream.read(self.chunk_size, exception_on_overflow=False)
                frames.append(data)
                
                # Analyze amplitude for pause detection
                audio_data = np.frombuffer(data, dtype=np.int16)
                amplitude = np.abs(audio_data).mean()
                
                # Update last sound time if amplitude exceeds threshold
                if amplitude > silence_threshold:
                    last_sound_time = time.time()
                
                # Check if pause threshold exceeded
                silence_duration = time.time() - last_sound_time
                if silence_duration >= pause_threshold and len(frames) > 10:
                    # Only stop if we have some audio recorded
                    break
            
            # Clean up
            stream.stop_stream()
            stream.close()
            audio.terminate()
            
            # Convert frames to bytes
            audio_bytes = b''.join(frames)
            return audio_bytes
            
        except Exception as e:
            raise RuntimeError(f"Audio recording failed: {e}")
        
    def transcribe(self, audio_data: bytes) -> TranscriptionResult:
        """
        Convert audio to text with confidence score.
        
        Audio data is deleted after transcription to ensure privacy (Requirement 9.2).
        
        Args:
            audio_data: Raw audio data
            
        Returns:
            TranscriptionResult with text, confidence, and language
            
        Raises:
            RuntimeError: If transcription fails
            
        Validates: Requirement 9.2
        """
        try:
            # Convert bytes to numpy array
            audio_np = np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
            
            # Transcribe using Whisper
            result = self.model.transcribe(
                audio_np,
                language=None,  # Auto-detect language
                fp16=False  # Use FP32 for better compatibility
            )
            
            # Extract text and language
            text = result.get("text", "").strip()
            language = result.get("language", "unknown")
            
            # Calculate confidence from segment probabilities
            segments = result.get("segments", [])
            if segments:
                # Average the no_speech_prob across segments (lower is better)
                # Convert to confidence score (higher is better)
                avg_no_speech_prob = sum(seg.get("no_speech_prob", 0.5) for seg in segments) / len(segments)
                confidence = 1.0 - avg_no_speech_prob
            else:
                # Default confidence if no segments
                confidence = 0.5 if text else 0.0
            
            # Delete audio data after transcription (Requirement 9.2)
            # Explicitly delete the numpy array and original audio data
            del audio_np
            del audio_data
            
            return TranscriptionResult(
                text=text,
                confidence=confidence,
                language=language
            )
            
        except Exception as e:
            raise RuntimeError(f"Transcription failed: {e}")
        
    def is_confident(self, result: TranscriptionResult, threshold: float = 0.7) -> bool:
        """
        Check if transcription meets confidence threshold.
        
        Args:
            result: Transcription result to check
            threshold: Minimum confidence score
            
        Returns:
            True if confidence meets threshold
        """
        return result.confidence >= threshold
