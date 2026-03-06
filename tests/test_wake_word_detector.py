"""
Unit tests for Wake-Word Detector component.

Tests wake-word detection, callback invocation, sensitivity adjustment,
and start/stop listening lifecycle.

Validates: Requirements 1.1, 1.2, 1.3, 1.4
"""

import pytest
from unittest.mock import Mock, patch, MagicMock, PropertyMock
import numpy as np
import sys
import struct

# Mock the external dependencies before importing the module
mock_pvporcupine = MagicMock()
mock_pyaudio = MagicMock()
sys.modules['pvporcupine'] = mock_pvporcupine
sys.modules['pyaudio'] = mock_pyaudio


class TestWakeWordDetector:
    """Test suite for WakeWordDetector class."""
    
    def test_init_with_access_key(self):
        """Test initialization with access key and default sensitivity."""
        from src.wake_word_detector import WakeWordDetector
        
        # Create a proper mock for Porcupine instance
        mock_porcupine_instance = Mock()
        mock_porcupine_instance.sample_rate = 16000
        mock_porcupine_instance.frame_length = 512
        
        with patch('src.wake_word_detector.pvporcupine.create', return_value=mock_porcupine_instance) as mock_create:
            detector = WakeWordDetector(access_key="test_key")
            
            assert detector.access_key == "test_key"
            assert detector.sensitivity == 0.5
            mock_create.assert_called_once_with(
                access_key="test_key",
                keywords=["porcupine"],
                sensitivities=[0.5]
            )
        
    def test_init_with_custom_sensitivity(self):
        """Test initialization with custom sensitivity value."""
        from src.wake_word_detector import WakeWordDetector
        
        # Create a proper mock for Porcupine instance
        mock_porcupine_instance = Mock()
        mock_porcupine_instance.sample_rate = 16000
        mock_porcupine_instance.frame_length = 512
        
        with patch('src.wake_word_detector.pvporcupine.create', return_value=mock_porcupine_instance):
            detector = WakeWordDetector(access_key="test_key", sensitivity=0.7)
            
            assert detector.sensitivity == 0.7
        
    def test_callback_registration(self):
        """Test callback registration for wake-word detection events."""
        from src.wake_word_detector import WakeWordDetector
        
        # Create a proper mock for Porcupine instance
        mock_porcupine_instance = Mock()
        mock_porcupine_instance.sample_rate = 16000
        mock_porcupine_instance.frame_length = 512
        
        with patch('src.wake_word_detector.pvporcupine.create', return_value=mock_porcupine_instance):
            detector = WakeWordDetector(access_key="test_key")
            callback = Mock()
            
            detector.on_wake_word_detected(callback)
            
            assert detector._callback == callback
        
    def test_start_listening(self):
        """Test start_listening begins audio monitoring."""
        from src.wake_word_detector import WakeWordDetector
        
        mock_porcupine_instance = Mock()
        mock_porcupine_instance.sample_rate = 16000
        mock_porcupine_instance.frame_length = 512
        
        with patch('src.wake_word_detector.pvporcupine.create', return_value=mock_porcupine_instance):
            detector = WakeWordDetector(access_key="test_key")
            detector.start_listening()
            
            assert detector._listening is True
            assert detector._listen_thread is not None
            
            # Cleanup
            detector.stop_listening()
        
    def test_stop_listening(self):
        """Test stop_listening stops audio monitoring."""
        from src.wake_word_detector import WakeWordDetector
        
        mock_porcupine_instance = Mock()
        mock_porcupine_instance.sample_rate = 16000
        mock_porcupine_instance.frame_length = 512
        
        with patch('src.wake_word_detector.pvporcupine.create', return_value=mock_porcupine_instance):
            detector = WakeWordDetector(access_key="test_key")
            detector._listening = True
            mock_thread = Mock()
            detector._listen_thread = mock_thread
            
            detector.stop_listening()
            
            assert detector._listening is False
            mock_thread.join.assert_called_once()
            assert detector._listen_thread is None
        
    def test_measure_noise_level(self):
        """Test noise level measurement in decibels."""
        from src.wake_word_detector import WakeWordDetector
        
        mock_porcupine_instance = Mock()
        mock_porcupine_instance.sample_rate = 16000
        mock_porcupine_instance.frame_length = 512
        
        with patch('src.wake_word_detector.pvporcupine.create', return_value=mock_porcupine_instance):
            detector = WakeWordDetector(access_key="test_key")
            
            # Test with silent audio
            silent_pcm = tuple([0] * 512)
            noise_level = detector._measure_noise_level(silent_pcm)
            assert noise_level == 0
            
            # Test with loud audio
            loud_pcm = tuple([10000] * 512)
            noise_level = detector._measure_noise_level(loud_pcm)
            assert noise_level > 0
        
    def test_adjust_sensitivity_for_noise(self):
        """Test sensitivity adjustment when noise exceeds 80 decibels."""
        from src.wake_word_detector import WakeWordDetector
        
        mock_porcupine_instance = Mock()
        mock_porcupine_instance.sample_rate = 16000
        mock_porcupine_instance.frame_length = 512
        
        with patch('src.wake_word_detector.pvporcupine.create', return_value=mock_porcupine_instance):
            detector = WakeWordDetector(access_key="test_key", sensitivity=0.5)
            original_sensitivity = detector.sensitivity
            
            detector._adjust_sensitivity_for_noise()
            
            # Sensitivity should be reduced (increased threshold)
            assert detector.sensitivity < original_sensitivity
            assert detector.sensitivity >= 0.3  # Minimum threshold
        
    def test_audio_feedback_on_detection(self):
        """Test audio feedback is played when wake-word is detected."""
        from src.wake_word_detector import WakeWordDetector
        
        mock_porcupine_instance = Mock()
        mock_porcupine_instance.sample_rate = 16000
        mock_porcupine_instance.frame_length = 512
        
        with patch('src.wake_word_detector.pvporcupine.create', return_value=mock_porcupine_instance):
            mock_pa_instance = Mock()
            mock_stream = Mock()
            mock_pa_instance.open.return_value = mock_stream
            
            detector = WakeWordDetector(access_key="test_key")
            detector._pa = mock_pa_instance
            
            detector._play_audio_feedback()
            
            # Verify audio stream was opened and written to
            mock_pa_instance.open.assert_called_once()
            mock_stream.write.assert_called_once()
            mock_stream.stop_stream.assert_called_once()
            mock_stream.close.assert_called_once()
        
    def test_callback_invoked_on_wake_word(self):
        """Test callback is invoked when wake-word is detected."""
        from src.wake_word_detector import WakeWordDetector
        import time
        
        # Setup mock Porcupine
        mock_porcupine_instance = Mock()
        mock_porcupine_instance.sample_rate = 16000
        mock_porcupine_instance.frame_length = 512
        mock_porcupine_instance.process.return_value = 0  # Wake-word detected
        
        # Setup mock PyAudio
        mock_pa_instance = Mock()
        mock_stream = Mock()
        # Create proper audio data
        audio_data = struct.pack("h" * 512, *([0] * 512))
        mock_stream.read.return_value = audio_data
        mock_pa_instance.open.return_value = mock_stream
        
        with patch('src.wake_word_detector.pvporcupine.create', return_value=mock_porcupine_instance), \
             patch('src.wake_word_detector.pyaudio.PyAudio', return_value=mock_pa_instance):
            
            detector = WakeWordDetector(access_key="test_key")
            callback = Mock()
            detector.on_wake_word_detected(callback)
            
            # Start listening and let it process one frame
            detector.start_listening()
            
            # Give the thread time to process
            time.sleep(0.5)
            
            # Stop listening
            detector.stop_listening()
            
            # Callback should have been invoked
            callback.assert_called()
        
    def test_cleanup_on_deletion(self):
        """Test resources are cleaned up when detector is deleted."""
        from src.wake_word_detector import WakeWordDetector
        
        mock_porcupine_instance = Mock()
        mock_porcupine_instance.sample_rate = 16000
        mock_porcupine_instance.frame_length = 512
        
        with patch('src.wake_word_detector.pvporcupine.create', return_value=mock_porcupine_instance):
            detector = WakeWordDetector(access_key="test_key")
            detector.__del__()
            
            mock_porcupine_instance.delete.assert_called_once()
