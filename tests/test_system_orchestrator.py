"""
Unit tests for System Orchestrator Module

Tests the InclusiveCitizenSystem class initialization, configuration loading,
component coordination, and error handling.
"""

import pytest
import tempfile
import yaml
import sys
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from datetime import datetime

# Mock missing dependencies before importing
sys.modules['pvporcupine'] = MagicMock()
sys.modules['pyaudio'] = MagicMock()
sys.modules['whisper'] = MagicMock()
sys.modules['chromadb'] = MagicMock()
sys.modules['chromadb.config'] = MagicMock()
sys.modules['sentence_transformers'] = MagicMock()
sys.modules['PyPDF2'] = MagicMock()
sys.modules['transformers'] = MagicMock()
sys.modules['torch'] = MagicMock()
sys.modules['pyttsx3'] = MagicMock()

from src.system_orchestrator import InclusiveCitizenSystem
from src.models import SystemConfig, ComponentStatus, ErrorLog


class TestSystemOrchestratorInitialization:
    """Test system initialization and configuration loading."""
    
    def test_init_with_valid_config(self):
        """Test system initializes successfully with valid configuration."""
        config = SystemConfig(
            porcupine_access_key="test_key_123",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        # Mock all component initializations
        with patch('src.system_orchestrator.WakeWordDetector'), \
             patch('src.system_orchestrator.VoiceQueryProcessor'), \
             patch('src.system_orchestrator.DocumentRetriever'), \
             patch('src.system_orchestrator.MCPAgent'), \
             patch('src.system_orchestrator.ResponseGenerator'), \
             patch('src.system_orchestrator.TextToSpeechEngine'):
            
            system = InclusiveCitizenSystem(config)
            
            assert system.config == config
            assert system.state.current_state == "idle"
            assert len(system.component_statuses) == 6
            assert all(status.initialized for status in system.component_statuses)
    
    def test_init_fails_with_missing_access_key(self):
        """Test initialization fails when Porcupine access key is missing."""
        # SystemConfig validation happens in __post_init__, so it raises before system init
        with pytest.raises(ValueError, match="Porcupine access key"):
            config = SystemConfig(
                porcupine_access_key="",
                chroma_db_path="./test_chroma",
                model_name="test-model",
                documents_directory="./test_docs",
                tts_language="ms-MY",
                log_level="INFO"
            )
    
    def test_from_config_file_loads_yaml(self):
        """Test loading configuration from YAML file."""
        # Create temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            config_data = {
                'porcupine': {'access_key': 'test_key'},
                'chromadb': {'path': './test_chroma'},
                'language_model': {'model_name': 'test-model'},
                'documents': {'directory': './test_docs'},
                'tts': {'language': 'ms-MY'},
                'logging': {'level': 'INFO'}
            }
            yaml.dump(config_data, f)
            config_path = f.name
        
        try:
            # Mock all component initializations
            with patch('src.system_orchestrator.WakeWordDetector'), \
                 patch('src.system_orchestrator.VoiceQueryProcessor'), \
                 patch('src.system_orchestrator.DocumentRetriever'), \
                 patch('src.system_orchestrator.MCPAgent'), \
                 patch('src.system_orchestrator.ResponseGenerator'), \
                 patch('src.system_orchestrator.TextToSpeechEngine'):
                
                system = InclusiveCitizenSystem.from_config_file(config_path)
                
                assert system.config.porcupine_access_key == 'test_key'
                assert system.config.model_name == 'test-model'
        finally:
            Path(config_path).unlink()
    
    def test_from_config_file_missing_file(self):
        """Test error when config file doesn't exist."""
        with pytest.raises(FileNotFoundError):
            InclusiveCitizenSystem.from_config_file("nonexistent.yaml")
    
    def test_component_status_tracking(self):
        """Test that component initialization status is tracked correctly."""
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        with patch('src.system_orchestrator.WakeWordDetector'), \
             patch('src.system_orchestrator.VoiceQueryProcessor'), \
             patch('src.system_orchestrator.DocumentRetriever'), \
             patch('src.system_orchestrator.MCPAgent'), \
             patch('src.system_orchestrator.ResponseGenerator'), \
             patch('src.system_orchestrator.TextToSpeechEngine'):
            
            system = InclusiveCitizenSystem(config)
            
            # Check all expected components are tracked
            component_names = [status.component_name for status in system.component_statuses]
            assert "Wake-Word Detector" in component_names
            assert "Voice Query Processor" in component_names
            assert "Document Retriever" in component_names
            assert "MCP Agent" in component_names
            assert "Response Generator" in component_names
            assert "Text-to-Speech Engine" in component_names


class TestSystemOrchestratorLifecycle:
    """Test system start, stop, and state management."""
    
    def test_start_begins_wake_word_listening(self):
        """Test that start() activates wake-word detection."""
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        mock_detector = Mock()
        
        with patch('src.system_orchestrator.WakeWordDetector', return_value=mock_detector), \
             patch('src.system_orchestrator.VoiceQueryProcessor'), \
             patch('src.system_orchestrator.DocumentRetriever'), \
             patch('src.system_orchestrator.MCPAgent'), \
             patch('src.system_orchestrator.ResponseGenerator'), \
             patch('src.system_orchestrator.TextToSpeechEngine'):
            
            system = InclusiveCitizenSystem(config)
            system.start()
            
            mock_detector.start_listening.assert_called_once()
            assert system.state.current_state == "idle"
            assert system._running is True
    
    def test_stop_gracefully_shuts_down(self):
        """Test that stop() gracefully shuts down all components."""
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        mock_detector = Mock()
        mock_tts = Mock()
        mock_tts.is_speaking.return_value = True
        
        with patch('src.system_orchestrator.WakeWordDetector', return_value=mock_detector), \
             patch('src.system_orchestrator.VoiceQueryProcessor'), \
             patch('src.system_orchestrator.DocumentRetriever'), \
             patch('src.system_orchestrator.MCPAgent'), \
             patch('src.system_orchestrator.ResponseGenerator'), \
             patch('src.system_orchestrator.TextToSpeechEngine', return_value=mock_tts):
            
            system = InclusiveCitizenSystem(config)
            system.start()
            system.stop()
            
            mock_detector.stop_listening.assert_called_once()
            mock_tts.stop.assert_called_once()
            assert system._running is False
    
    def test_wake_word_callback_interrupts_speech(self):
        """Test that wake-word detection interrupts ongoing speech."""
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        mock_tts = Mock()
        mock_tts.is_speaking.return_value = True
        mock_voice_processor = Mock()
        # Mock the record_query to avoid actual recording
        mock_voice_processor.record_query.side_effect = Exception("Stop test here")
        
        with patch('src.system_orchestrator.WakeWordDetector'), \
             patch('src.system_orchestrator.VoiceQueryProcessor', return_value=mock_voice_processor), \
             patch('src.system_orchestrator.DocumentRetriever'), \
             patch('src.system_orchestrator.MCPAgent'), \
             patch('src.system_orchestrator.ResponseGenerator'), \
             patch('src.system_orchestrator.TextToSpeechEngine', return_value=mock_tts):
            
            system = InclusiveCitizenSystem(config)
            
            # Simulate wake-word detection (will fail at record_query)
            try:
                system._on_wake_word_detected()
            except:
                pass  # Expected to fail at record_query
            
            # Should stop ongoing speech
            mock_tts.stop.assert_called_once()


class TestQueryProcessing:
    """Test query processing pipeline."""
    
    def test_handle_query_processes_complete_pipeline(self):
        """Test that handle_query orchestrates the complete pipeline."""
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        mock_response_gen = Mock()
        mock_response_gen.generate_response.return_value = "Test response"
        
        mock_tts = Mock()
        mock_tts.is_speaking.return_value = False
        
        with patch('src.system_orchestrator.WakeWordDetector'), \
             patch('src.system_orchestrator.VoiceQueryProcessor'), \
             patch('src.system_orchestrator.DocumentRetriever'), \
             patch('src.system_orchestrator.MCPAgent'), \
             patch('src.system_orchestrator.ResponseGenerator', return_value=mock_response_gen), \
             patch('src.system_orchestrator.TextToSpeechEngine', return_value=mock_tts):
            
            system = InclusiveCitizenSystem(config)
            system.handle_query("What is the tax rate?")
            
            # Verify pipeline execution
            mock_response_gen.generate_response.assert_called_once_with("What is the tax rate?", timeout=10)
            mock_tts.speak.assert_called_once_with("Test response", interruptible=True)
            
            # Verify state transitions
            assert system.state.current_state == "idle"
            assert system.state.last_query is not None
            assert system.state.last_response is not None
    
    def test_low_confidence_transcription_requests_repeat(self):
        """Test that low confidence transcription triggers repeat request."""
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        mock_voice_processor = Mock()
        mock_transcription = Mock()
        mock_transcription.text = "unclear"
        mock_transcription.confidence = 0.5
        mock_voice_processor.transcribe.return_value = mock_transcription
        mock_voice_processor.is_confident.return_value = False
        mock_voice_processor.record_query.return_value = b"audio_data"
        
        mock_tts = Mock()
        
        with patch('src.system_orchestrator.WakeWordDetector'), \
             patch('src.system_orchestrator.VoiceQueryProcessor', return_value=mock_voice_processor), \
             patch('src.system_orchestrator.DocumentRetriever'), \
             patch('src.system_orchestrator.MCPAgent'), \
             patch('src.system_orchestrator.ResponseGenerator'), \
             patch('src.system_orchestrator.TextToSpeechEngine', return_value=mock_tts):
            
            system = InclusiveCitizenSystem(config)
            system._capture_and_process_query()
            
            # Should request repeat (may be called in handle_error too)
            assert mock_tts.speak.call_count >= 1
            # Check that at least one call contains "repeat"
            calls = [str(call) for call in mock_tts.speak.call_args_list]
            assert any("repeat" in str(call).lower() for call in calls)


class TestErrorHandling:
    """Test error handling and user feedback."""
    
    def test_handle_error_logs_and_provides_feedback(self):
        """Test that handle_error logs error and provides user feedback."""
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        mock_tts = Mock()
        
        with patch('src.system_orchestrator.WakeWordDetector'), \
             patch('src.system_orchestrator.VoiceQueryProcessor'), \
             patch('src.system_orchestrator.DocumentRetriever'), \
             patch('src.system_orchestrator.MCPAgent'), \
             patch('src.system_orchestrator.ResponseGenerator'), \
             patch('src.system_orchestrator.TextToSpeechEngine', return_value=mock_tts):
            
            system = InclusiveCitizenSystem(config)
            
            error = ValueError("Test error")
            system.handle_error(error, "Test Component")
            
            # Should increment error count
            assert system.state.error_count == 1
            
            # Should provide audio feedback
            mock_tts.speak.assert_called_once()
    
    def test_error_feedback_messages(self):
        """Test appropriate error feedback messages for different error types."""
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        with patch('src.system_orchestrator.WakeWordDetector'), \
             patch('src.system_orchestrator.VoiceQueryProcessor'), \
             patch('src.system_orchestrator.DocumentRetriever'), \
             patch('src.system_orchestrator.MCPAgent'), \
             patch('src.system_orchestrator.ResponseGenerator'), \
             patch('src.system_orchestrator.TextToSpeechEngine'):
            
            system = InclusiveCitizenSystem(config)
            
            # Test transcription error
            msg = system._get_error_feedback_message(
                ValueError("transcription failed"),
                "Voice Query Processor"
            )
            assert "repeat" in msg.lower()
            
            # Test no results error
            msg = system._get_error_feedback_message(
                ValueError("no results found"),
                "Document Retriever"
            )
            assert "couldn't find" in msg.lower()
            
            # Test timeout error
            msg = system._get_error_feedback_message(
                TimeoutError("timeout exceeded"),
                "Response Generator"
            )
            assert "too long" in msg.lower()
            
            # Test connection error
            msg = system._get_error_feedback_message(
                ConnectionError("connection failed"),
                "MCP Agent"
            )
            assert "technical" in msg.lower()
