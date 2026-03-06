"""
Unit tests for TextToSpeechEngine.

Tests the text-to-speech conversion and audio playback functionality.
"""

import pytest
import time
from unittest.mock import Mock, patch, MagicMock
from src.tts_engine import TextToSpeechEngine


class TestTextToSpeechEngine:
    """Test suite for TextToSpeechEngine class."""
    
    @patch('src.tts_engine.pyttsx3.init')
    def test_init_with_default_language(self, mock_pyttsx3_init):
        """Test initialization with default Bahasa Malaysia language."""
        mock_engine = Mock()
        mock_engine.getProperty.return_value = []
        mock_pyttsx3_init.return_value = mock_engine
        
        tts = TextToSpeechEngine()
        
        assert tts.language == "ms-MY"
        assert tts._engine is not None
        assert not tts._is_speaking
        mock_pyttsx3_init.assert_called_once()
    
    @patch('src.tts_engine.pyttsx3.init')
    def test_init_with_custom_language(self, mock_pyttsx3_init):
        """Test initialization with custom language."""
        mock_engine = Mock()
        mock_engine.getProperty.return_value = []
        mock_pyttsx3_init.return_value = mock_engine
        
        tts = TextToSpeechEngine(language="en-US")
        
        assert tts.language == "en-US"
        assert tts._engine is not None
    
    @patch('src.tts_engine.pyttsx3.init')
    def test_configure_voice_bahasa_malaysia(self, mock_pyttsx3_init):
        """Test voice configuration for Bahasa Malaysia."""
        mock_engine = Mock()
        mock_voice_ms = Mock()
        mock_voice_ms.name = "Microsoft Hazel - Malay (Malaysia)"
        mock_voice_ms.id = "ms-MY-voice"
        
        mock_voice_en = Mock()
        mock_voice_en.name = "Microsoft David - English (US)"
        mock_voice_en.id = "en-US-voice"
        
        mock_engine.getProperty.return_value = [mock_voice_ms, mock_voice_en]
        mock_pyttsx3_init.return_value = mock_engine
        
        tts = TextToSpeechEngine(language="ms-MY")
        
        # Should set the Malaysian voice
        mock_engine.setProperty.assert_called_with('voice', 'ms-MY-voice')
    
    @patch('src.tts_engine.pyttsx3.init')
    def test_configure_voice_english(self, mock_pyttsx3_init):
        """Test voice configuration for English."""
        mock_engine = Mock()
        mock_voice_en = Mock()
        mock_voice_en.name = "Microsoft David - English (US)"
        mock_voice_en.id = "en-US-voice"
        
        mock_voice_ms = Mock()
        mock_voice_ms.name = "Microsoft Hazel - Malay (Malaysia)"
        mock_voice_ms.id = "ms-MY-voice"
        
        mock_engine.getProperty.return_value = [mock_voice_en, mock_voice_ms]
        mock_pyttsx3_init.return_value = mock_engine
        
        tts = TextToSpeechEngine(language="en-US")
        
        # Should set the English voice
        mock_engine.setProperty.assert_called_with('voice', 'en-US-voice')
    
    @patch('src.tts_engine.pyttsx3.init')
    def test_speak_basic(self, mock_pyttsx3_init):
        """Test basic speak functionality."""
        mock_engine = Mock()
        mock_engine.getProperty.return_value = []
        mock_pyttsx3_init.return_value = mock_engine
        
        tts = TextToSpeechEngine()
        tts.speak("Hello world")
        
        # Give thread time to start
        time.sleep(0.1)
        
        assert tts._is_speaking or tts._speech_thread is not None
        mock_engine.say.assert_called_once_with("Hello world")
    
    @patch('src.tts_engine.pyttsx3.init')
    def test_speak_empty_text(self, mock_pyttsx3_init):
        """Test speak with empty text does nothing."""
        mock_engine = Mock()
        mock_engine.getProperty.return_value = []
        mock_pyttsx3_init.return_value = mock_engine
        
        tts = TextToSpeechEngine()
        tts.speak("")
        
        assert not tts._is_speaking
        mock_engine.say.assert_not_called()
    
    @patch('src.tts_engine.pyttsx3.init')
    def test_speak_interruptible(self, mock_pyttsx3_init):
        """Test speak with interruptible flag."""
        mock_engine = Mock()
        mock_engine.getProperty.return_value = []
        mock_pyttsx3_init.return_value = mock_engine
        
        tts = TextToSpeechEngine()
        tts.speak("Test message", interruptible=True)
        
        assert tts._interruptible is True
    
    @patch('src.tts_engine.pyttsx3.init')
    def test_speak_non_interruptible(self, mock_pyttsx3_init):
        """Test speak with non-interruptible flag."""
        mock_engine = Mock()
        mock_engine.getProperty.return_value = []
        mock_pyttsx3_init.return_value = mock_engine
        
        tts = TextToSpeechEngine()
        tts.speak("Test message", interruptible=False)
        
        assert tts._interruptible is False
    
    @patch('src.tts_engine.pyttsx3.init')
    def test_stop_while_speaking(self, mock_pyttsx3_init):
        """Test stopping audio playback while speaking."""
        mock_engine = Mock()
        mock_engine.getProperty.return_value = []
        mock_pyttsx3_init.return_value = mock_engine
        
        tts = TextToSpeechEngine()
        tts._is_speaking = True
        tts.stop()
        
        assert not tts._is_speaking
        mock_engine.stop.assert_called_once()
    
    @patch('src.tts_engine.pyttsx3.init')
    def test_stop_while_not_speaking(self, mock_pyttsx3_init):
        """Test stopping when not speaking does nothing harmful."""
        mock_engine = Mock()
        mock_engine.getProperty.return_value = []
        mock_pyttsx3_init.return_value = mock_engine
        
        tts = TextToSpeechEngine()
        tts.stop()
        
        assert not tts._is_speaking
        # stop() should not be called on engine if not speaking
        mock_engine.stop.assert_not_called()
    
    @patch('src.tts_engine.pyttsx3.init')
    def test_is_speaking_true(self, mock_pyttsx3_init):
        """Test is_speaking returns True when speaking."""
        mock_engine = Mock()
        mock_engine.getProperty.return_value = []
        mock_pyttsx3_init.return_value = mock_engine
        
        tts = TextToSpeechEngine()
        tts._is_speaking = True
        
        assert tts.is_speaking() is True
    
    @patch('src.tts_engine.pyttsx3.init')
    def test_is_speaking_false(self, mock_pyttsx3_init):
        """Test is_speaking returns False when not speaking."""
        mock_engine = Mock()
        mock_engine.getProperty.return_value = []
        mock_pyttsx3_init.return_value = mock_engine
        
        tts = TextToSpeechEngine()
        
        assert tts.is_speaking() is False
    
    @patch('src.tts_engine.pyttsx3.init')
    def test_speak_interrupts_previous_playback(self, mock_pyttsx3_init):
        """Test that calling speak while already speaking stops previous playback."""
        mock_engine = Mock()
        mock_engine.getProperty.return_value = []
        mock_pyttsx3_init.return_value = mock_engine
        
        tts = TextToSpeechEngine()
        
        # Start first speech
        tts._is_speaking = True
        
        # Start second speech (should interrupt first)
        tts.speak("Second message")
        
        # Should have called stop on the engine
        mock_engine.stop.assert_called()
    
    @patch('src.tts_engine.pyttsx3.init')
    def test_speak_bahasa_malaysia_text(self, mock_pyttsx3_init):
        """Test speaking Bahasa Malaysia text."""
        mock_engine = Mock()
        mock_engine.getProperty.return_value = []
        mock_pyttsx3_init.return_value = mock_engine
        
        tts = TextToSpeechEngine(language="ms-MY")
        tts.speak("Selamat pagi, apa khabar?")
        
        time.sleep(0.1)
        
        mock_engine.say.assert_called_once_with("Selamat pagi, apa khabar?")
    
    @patch('src.tts_engine.pyttsx3.init')
    def test_speak_english_text(self, mock_pyttsx3_init):
        """Test speaking English text."""
        mock_engine = Mock()
        mock_engine.getProperty.return_value = []
        mock_pyttsx3_init.return_value = mock_engine
        
        tts = TextToSpeechEngine(language="en-US")
        tts.speak("Good morning, how are you?")
        
        time.sleep(0.1)
        
        mock_engine.say.assert_called_once_with("Good morning, how are you?")
    
    @patch('src.tts_engine.pyttsx3.init')
    def test_speak_long_text(self, mock_pyttsx3_init):
        """Test speaking longer text passages."""
        mock_engine = Mock()
        mock_engine.getProperty.return_value = []
        mock_pyttsx3_init.return_value = mock_engine
        
        long_text = "This is a longer text passage that contains multiple sentences. " * 5
        
        tts = TextToSpeechEngine()
        tts.speak(long_text)
        
        time.sleep(0.1)
        
        mock_engine.say.assert_called_once_with(long_text)
    
    @patch('src.tts_engine.pyttsx3.init')
    def test_threading_behavior(self, mock_pyttsx3_init):
        """Test that speak runs in a separate thread."""
        mock_engine = Mock()
        mock_engine.getProperty.return_value = []
        
        # Make runAndWait block briefly to test threading
        def slow_run():
            time.sleep(0.2)
        
        mock_engine.runAndWait = slow_run
        mock_pyttsx3_init.return_value = mock_engine
        
        tts = TextToSpeechEngine()
        tts.speak("Test threading")
        
        # Should return immediately (not block)
        # If it blocks, this assertion would take 0.2 seconds
        assert tts._speech_thread is not None
        assert tts._speech_thread.daemon is True
