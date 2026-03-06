"""
Tests for Voice Query Processor Module

Tests the VoiceQueryProcessor class for audio capture and transcription.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from src.voice_query_processor import VoiceQueryProcessor, TranscriptionResult


class TestVoiceQueryProcessor:
    """Test suite for VoiceQueryProcessor class."""
    
    def test_init_loads_whisper_model(self):
        """Test that __init__ successfully loads Whisper model."""
        with patch('src.voice_query_processor.whisper') as mock_whisper:
            mock_whisper.load_model.return_value = Mock()
            
            processor = VoiceQueryProcessor(transcription_model="base")
            
            assert processor.transcription_model == "base"
            mock_whisper.load_model.assert_called_once_with("base")
            assert processor.model is not None
    
    def test_init_raises_on_model_load_failure(self):
        """Test that __init__ raises RuntimeError when model loading fails."""
        with patch('src.voice_query_processor.whisper') as mock_whisper:
            mock_whisper.load_model.side_effect = Exception("Model not found")
            
            with pytest.raises(RuntimeError, match="Failed to load Whisper model"):
                VoiceQueryProcessor(transcription_model="invalid")
    
    def test_init_configures_audio_settings(self):
        """Test that __init__ sets correct audio configuration."""
        with patch('src.voice_query_processor.whisper') as mock_whisper:
            mock_whisper.load_model.return_value = Mock()
            
            processor = VoiceQueryProcessor()
            
            assert processor.sample_rate == 16000  # Whisper expects 16kHz
            assert processor.channels == 1  # Mono audio
            assert processor.chunk_size == 1024
    
    def test_record_query_respects_max_duration(self):
        """Test that record_query stops at max_duration (Requirement 2.2)."""
        with patch('src.voice_query_processor.whisper') as mock_whisper, \
             patch('src.voice_query_processor.pyaudio') as mock_pyaudio, \
             patch('src.voice_query_processor.time') as mock_time:
            
            mock_whisper.load_model.return_value = Mock()
            
            # Setup mock audio stream
            mock_stream = Mock()
            mock_audio = Mock()
            mock_audio.open.return_value = mock_stream
            mock_pyaudio.PyAudio.return_value = mock_audio
            
            # Simulate time progression to exceed max_duration
            time_values = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
            mock_time.time.side_effect = time_values
            
            # Mock audio data with high amplitude (not silence)
            audio_chunk = np.random.randint(-1000, 1000, 1024, dtype=np.int16).tobytes()
            mock_stream.read.return_value = audio_chunk
            
            processor = VoiceQueryProcessor()
            
            # Record with 2 second max duration
            result = processor.record_query(max_duration=2, pause_threshold=5.0)
            
            assert isinstance(result, bytes)
            mock_stream.stop_stream.assert_called_once()
            mock_stream.close.assert_called_once()
    
    def test_record_query_detects_pause(self):
        """Test that record_query stops on pause detection (Requirement 2.3)."""
        with patch('src.voice_query_processor.whisper') as mock_whisper, \
             patch('src.voice_query_processor.pyaudio') as mock_pyaudio, \
             patch('src.voice_query_processor.time') as mock_time:
            
            mock_whisper.load_model.return_value = Mock()
            
            # Setup mock audio stream
            mock_stream = Mock()
            mock_audio = Mock()
            mock_audio.open.return_value = mock_stream
            mock_pyaudio.PyAudio.return_value = mock_audio
            
            # Create audio chunks: sound followed by silence
            sound_chunk = np.random.randint(-1000, 1000, 1024, dtype=np.int16).tobytes()
            silence_chunk = np.zeros(1024, dtype=np.int16).tobytes()
            
            # Provide limited chunks to force exit via pause detection
            # 15 sound chunks + 35 silence chunks should trigger pause after 2 seconds
            mock_stream.read.side_effect = [sound_chunk] * 15 + [silence_chunk] * 35
            
            # Mock time to simulate pause detection
            # Each chunk is ~0.064 seconds (1024 samples / 16000 Hz)
            # Generate enough time values to cover all iterations
            time_values = [0.0] + [0.064 * i for i in range(1, 100)]
            mock_time.time.side_effect = iter(time_values)
            
            processor = VoiceQueryProcessor()
            
            # Record with 2 second pause threshold
            result = processor.record_query(max_duration=30, pause_threshold=2.0)
            
            assert isinstance(result, bytes)
            assert len(result) > 0
            mock_stream.stop_stream.assert_called_once()
    
    def test_record_query_raises_on_audio_failure(self):
        """Test that record_query raises RuntimeError on audio failure."""
        with patch('src.voice_query_processor.whisper') as mock_whisper, \
             patch('src.voice_query_processor.pyaudio') as mock_pyaudio:
            
            mock_whisper.load_model.return_value = Mock()
            mock_pyaudio.PyAudio.side_effect = Exception("Audio device not found")
            
            processor = VoiceQueryProcessor()
            
            with pytest.raises(RuntimeError, match="Audio recording failed"):
                processor.record_query()
    
    def test_transcribe_converts_audio_to_text(self):
        """Test that transcribe converts audio bytes to text (Requirement 2.4)."""
        with patch('src.voice_query_processor.whisper') as mock_whisper:
            mock_model = Mock()
            mock_model.transcribe.return_value = {
                "text": "Hello, how are you?",
                "language": "en",
                "segments": [
                    {"no_speech_prob": 0.1},
                    {"no_speech_prob": 0.2}
                ]
            }
            mock_whisper.load_model.return_value = mock_model
            
            processor = VoiceQueryProcessor()
            
            # Create sample audio data
            audio_data = np.random.randint(-1000, 1000, 16000, dtype=np.int16).tobytes()
            
            result = processor.transcribe(audio_data)
            
            assert isinstance(result, TranscriptionResult)
            assert result.text == "Hello, how are you?"
            assert result.language == "en"
            assert 0.0 <= result.confidence <= 1.0
    
    def test_transcribe_calculates_confidence_score(self):
        """Test that transcribe calculates confidence from segments."""
        with patch('src.voice_query_processor.whisper') as mock_whisper:
            mock_model = Mock()
            mock_model.transcribe.return_value = {
                "text": "Test transcription",
                "language": "en",
                "segments": [
                    {"no_speech_prob": 0.1},
                    {"no_speech_prob": 0.3}
                ]
            }
            mock_whisper.load_model.return_value = mock_model
            
            processor = VoiceQueryProcessor()
            audio_data = np.random.randint(-1000, 1000, 16000, dtype=np.int16).tobytes()
            
            result = processor.transcribe(audio_data)
            
            # Confidence should be 1 - average(0.1, 0.3) = 1 - 0.2 = 0.8
            assert result.confidence == pytest.approx(0.8, abs=0.01)
    
    def test_transcribe_handles_empty_segments(self):
        """Test that transcribe handles results with no segments."""
        with patch('src.voice_query_processor.whisper') as mock_whisper:
            mock_model = Mock()
            mock_model.transcribe.return_value = {
                "text": "Short text",
                "language": "en",
                "segments": []
            }
            mock_whisper.load_model.return_value = mock_model
            
            processor = VoiceQueryProcessor()
            audio_data = np.random.randint(-1000, 1000, 16000, dtype=np.int16).tobytes()
            
            result = processor.transcribe(audio_data)
            
            assert result.confidence == 0.5  # Default confidence
    
    def test_transcribe_raises_on_failure(self):
        """Test that transcribe raises RuntimeError on failure (Requirement 2.6)."""
        with patch('src.voice_query_processor.whisper') as mock_whisper:
            mock_model = Mock()
            mock_model.transcribe.side_effect = Exception("Transcription error")
            mock_whisper.load_model.return_value = mock_model
            
            processor = VoiceQueryProcessor()
            audio_data = b"invalid audio data"
            
            with pytest.raises(RuntimeError, match="Transcription failed"):
                processor.transcribe(audio_data)
    
    def test_is_confident_returns_true_above_threshold(self):
        """Test that is_confident returns True when confidence >= threshold (Requirement 2.5)."""
        with patch('src.voice_query_processor.whisper') as mock_whisper:
            mock_whisper.load_model.return_value = Mock()
            
            processor = VoiceQueryProcessor()
            
            result = TranscriptionResult(text="Test", confidence=0.8, language="en")
            
            assert processor.is_confident(result, threshold=0.7) is True
    
    def test_is_confident_returns_false_below_threshold(self):
        """Test that is_confident returns False when confidence < threshold (Requirement 2.5)."""
        with patch('src.voice_query_processor.whisper') as mock_whisper:
            mock_whisper.load_model.return_value = Mock()
            
            processor = VoiceQueryProcessor()
            
            result = TranscriptionResult(text="Test", confidence=0.6, language="en")
            
            assert processor.is_confident(result, threshold=0.7) is False
    
    def test_is_confident_exact_threshold(self):
        """Test that is_confident returns True when confidence equals threshold."""
        with patch('src.voice_query_processor.whisper') as mock_whisper:
            mock_whisper.load_model.return_value = Mock()
            
            processor = VoiceQueryProcessor()
            
            result = TranscriptionResult(text="Test", confidence=0.7, language="en")
            
            assert processor.is_confident(result, threshold=0.7) is True
    
    def test_transcribe_strips_whitespace(self):
        """Test that transcribe strips leading/trailing whitespace from text."""
        with patch('src.voice_query_processor.whisper') as mock_whisper:
            mock_model = Mock()
            mock_model.transcribe.return_value = {
                "text": "  Hello world  ",
                "language": "en",
                "segments": [{"no_speech_prob": 0.2}]
            }
            mock_whisper.load_model.return_value = mock_model
            
            processor = VoiceQueryProcessor()
            audio_data = np.random.randint(-1000, 1000, 16000, dtype=np.int16).tobytes()
            
            result = processor.transcribe(audio_data)
            
            assert result.text == "Hello world"
    
    def test_transcribe_handles_empty_text(self):
        """Test that transcribe handles empty transcription results."""
        with patch('src.voice_query_processor.whisper') as mock_whisper:
            mock_model = Mock()
            mock_model.transcribe.return_value = {
                "text": "",
                "language": "en",
                "segments": []
            }
            mock_whisper.load_model.return_value = mock_model
            
            processor = VoiceQueryProcessor()
            audio_data = np.random.randint(-1000, 1000, 16000, dtype=np.int16).tobytes()
            
            result = processor.transcribe(audio_data)
            
            assert result.text == ""
            assert result.confidence == 0.0  # Empty text should have 0 confidence
