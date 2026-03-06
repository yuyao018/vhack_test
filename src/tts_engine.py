"""
Text-to-Speech Engine Module

Converts text responses to audio and plays them through system output.
"""

import pyttsx3
import threading
import logging
from typing import Optional
from datetime import datetime

logger = logging.getLogger(__name__)


class TextToSpeechEngine:
    """
    Converts text to speech and manages audio playback.
    
    Validates: Requirements 6.1, 6.2, 6.3, 6.4, 6.5
    """
    
    def __init__(self, language: str = "ms-MY"):
        """
        Initialize TTS engine with language preference.
        
        Args:
            language: Language code (e.g., "ms-MY" for Bahasa Malaysia)
            
        Raises:
            RuntimeError: If TTS engine initialization fails
        
        Validates: Requirement 6.3
        """
        self.language = language
        self._is_speaking = False
        self._engine: Optional[pyttsx3.Engine] = None
        self._speech_thread: Optional[threading.Thread] = None
        self._interruptible = True
        self._initialization_failed = False
        
        # Initialize pyttsx3 engine with error handling
        try:
            self._engine = pyttsx3.init()
            # Configure voice based on language
            self._configure_voice()
        except Exception as e:
            # TTS engine initialization failed (Requirement 7.5)
            error_msg = f"Failed to initialize TTS engine: {e}"
            logger.error(f"[{datetime.now().isoformat()}] Text-to-Speech Engine - {error_msg}")
            self._initialization_failed = True
            # Don't raise - allow system to continue with text fallback
        
    def _configure_voice(self) -> None:
        """
        Configure the TTS engine voice based on language setting.
        
        Supports Bahasa Malaysia (ms-MY) and English voices.
        """
        if self._engine is None:
            return
            
        voices = self._engine.getProperty('voices')
        
        # Try to find a voice matching the language
        # For ms-MY (Bahasa Malaysia), look for Malaysian or Indonesian voices
        # For en-US or en-GB, look for English voices
        target_voice = None
        
        if self.language.startswith('ms'):
            # Look for Malaysian/Indonesian voice
            for voice in voices:
                if 'malay' in voice.name.lower() or 'indonesia' in voice.name.lower():
                    target_voice = voice
                    break
        elif self.language.startswith('en'):
            # Look for English voice
            for voice in voices:
                if 'english' in voice.name.lower():
                    target_voice = voice
                    break
        
        # Set the voice if found, otherwise use default
        if target_voice:
            self._engine.setProperty('voice', target_voice.id)
        
    def speak(self, text: str, interruptible: bool = True) -> None:
        """
        Convert text to speech and play audio.
        
        Implements TTS engine failure handling with text fallback (Requirement 7.5).
        If TTS fails, displays text to console as fallback.
        
        Args:
            text: Text to convert to speech
            interruptible: Whether audio can be interrupted by wake-word
        
        Validates: Requirements 6.1, 6.2, 6.4, 7.5
        """
        if not text:
            return
        
        # Check if TTS engine failed to initialize
        if self._initialization_failed or self._engine is None:
            # Text fallback when TTS engine unavailable (Requirement 7.5)
            logger.warning("TTS engine unavailable, using text fallback")
            print("\n" + "="*60)
            print("SYSTEM RESPONSE (TTS unavailable):")
            print(text)
            print("="*60 + "\n")
            return
            
        # Stop any current playback if speaking
        if self._is_speaking:
            self.stop()
        
        self._interruptible = interruptible
        self._is_speaking = True
        
        # Run speech in a separate thread to allow interruption
        def _speak_thread():
            try:
                if self._engine:
                    self._engine.say(text)
                    self._engine.runAndWait()
            except Exception as e:
                # TTS engine failure during playback (Requirement 7.5)
                error_msg = f"TTS playback error: {e}"
                logger.error(f"[{datetime.now().isoformat()}] Text-to-Speech Engine - {error_msg}")
                # Text fallback on TTS failure
                print("\n" + "="*60)
                print("SYSTEM RESPONSE (TTS error):")
                print(text)
                print("="*60 + "\n")
            finally:
                self._is_speaking = False
        
        self._speech_thread = threading.Thread(target=_speak_thread, daemon=True)
        self._speech_thread.start()
        
    def stop(self) -> None:
        """
        Stop current audio playback.
        
        Validates: Requirement 6.4 (interruptible playback)
        """
        if self._engine and self._is_speaking:
            # Stop the engine
            self._engine.stop()
            self._is_speaking = False
        
    def is_speaking(self) -> bool:
        """
        Check if audio is currently playing.
        
        Returns:
            True if audio is playing
        
        Validates: Requirement 6.5
        """
        return self._is_speaking
