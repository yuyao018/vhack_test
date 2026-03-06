"""
Integration tests for The Inclusive Citizen system.

Tests end-to-end system behavior across all components working together,
including complete query flows, document pipelines, error recovery,
state transitions, and wake-word interruption.

**Validates: Requirements 1.1, 2.1, 4.1, 5.1, 6.1, 6.4, 6.5**
"""

import pytest
import sys
import time
import tempfile
import yaml
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, call
from datetime import datetime

# Mock all external dependencies before importing
mock_modules = {
    'pvporcupine': MagicMock(),
    'whisper': MagicMock(),
    'pyaudio': MagicMock(),
    'chromadb': MagicMock(),
    'chromadb.config': MagicMock(),
    'sentence_transformers': MagicMock(),
    'transformers': MagicMock(),
    'torch': MagicMock(),
    'pyttsx3': MagicMock(),
    'PyPDF2': MagicMock(),
}

for module_name, mock_module in mock_modules.items():
    if module_name not in sys.modules:
        sys.modules[module_name] = mock_module

from src.system_orchestrator import InclusiveCitizenSystem
from src.models import (
    SystemConfig,
    TranscriptionResult,
    DocumentChunk,
    Query,
    Response
)


class TestCompleteQueryFlow:
    """
    Test complete query flow: wake-word → query → search → response → TTS.
    
    **Validates: Requirements 1.1, 2.1, 4.1, 5.1, 6.1**
    """

    
    @patch('src.system_orchestrator.WakeWordDetector')
    @patch('src.system_orchestrator.VoiceQueryProcessor')
    @patch('src.system_orchestrator.DocumentRetriever')
    @patch('src.system_orchestrator.MCPAgent')
    @patch('src.system_orchestrator.ResponseGenerator')
    @patch('src.system_orchestrator.TextToSpeechEngine')
    def test_complete_query_flow_success(
        self,
        mock_tts_class,
        mock_response_gen_class,
        mock_mcp_class,
        mock_doc_retriever_class,
        mock_voice_processor_class,
        mock_wake_word_class
    ):
        """
        Test complete end-to-end query flow from wake-word to TTS response.
        
        **Validates: Requirements 1.1, 2.1, 4.1, 5.1, 6.1**
        """
        # Setup mocks
        mock_wake_word = Mock()
        mock_wake_word_class.return_value = mock_wake_word
        
        mock_voice_processor = Mock()
        mock_transcription = TranscriptionResult(
            text="What is the tax rate for small businesses?",
            confidence=0.95,
            language="en"
        )
        mock_voice_processor.record_query.return_value = b"audio_data"
        mock_voice_processor.transcribe.return_value = mock_transcription
        mock_voice_processor.is_confident.return_value = True
        mock_voice_processor_class.return_value = mock_voice_processor
        
        mock_doc_retriever = Mock()
        mock_doc_retriever_class.return_value = mock_doc_retriever
        
        mock_mcp = Mock()
        mock_mcp_class.return_value = mock_mcp
        
        mock_response_gen = Mock()
        mock_response_gen.generate_response.return_value = "The tax rate for small businesses is 15%, according to the 2024 Budget document."
        mock_response_gen_class.return_value = mock_response_gen
        
        mock_tts = Mock()
        mock_tts.is_speaking.return_value = False
        mock_tts_class.return_value = mock_tts
        
        # Create system
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        system = InclusiveCitizenSystem(config)
        system.start()
        
        # Simulate wake-word detection and query processing
        system._on_wake_word_detected()
        
        # Verify complete pipeline execution
        # 1. Wake-word detected (Requirement 1.1)
        assert system.state.current_state == "idle"  # Returns to idle after processing
        
        # 2. Voice query captured (Requirement 2.1)
        mock_voice_processor.record_query.assert_called_once()
        mock_voice_processor.transcribe.assert_called_once_with(b"audio_data")
        
        # 3. Response generated (Requirements 4.1, 5.1)
        mock_response_gen.generate_response.assert_called_once()
        
        # 4. TTS delivered response (Requirement 6.1)
        mock_tts.speak.assert_called()
        speak_calls = [call[0][0] for call in mock_tts.speak.call_args_list]
        assert any("tax rate" in call.lower() for call in speak_calls)
        
        # Verify state tracking
        assert system.state.last_query is not None
        assert system.state.last_response is not None
        
        system.stop()

    
    @patch('src.system_orchestrator.WakeWordDetector')
    @patch('src.system_orchestrator.VoiceQueryProcessor')
    @patch('src.system_orchestrator.DocumentRetriever')
    @patch('src.system_orchestrator.MCPAgent')
    @patch('src.system_orchestrator.ResponseGenerator')
    @patch('src.system_orchestrator.TextToSpeechEngine')
    def test_query_flow_with_low_confidence_transcription(
        self,
        mock_tts_class,
        mock_response_gen_class,
        mock_mcp_class,
        mock_doc_retriever_class,
        mock_voice_processor_class,
        mock_wake_word_class
    ):
        """
        Test query flow when transcription confidence is low.
        
        System should request user to repeat the query.
        """
        # Setup mocks
        mock_wake_word = Mock()
        mock_wake_word_class.return_value = mock_wake_word
        
        mock_voice_processor = Mock()
        mock_transcription = TranscriptionResult(
            text="unclear audio",
            confidence=0.5,
            language="en"
        )
        mock_voice_processor.record_query.return_value = b"audio_data"
        mock_voice_processor.transcribe.return_value = mock_transcription
        mock_voice_processor.is_confident.return_value = False
        mock_voice_processor_class.return_value = mock_voice_processor
        
        mock_doc_retriever = Mock()
        mock_doc_retriever_class.return_value = mock_doc_retriever
        
        mock_mcp = Mock()
        mock_mcp_class.return_value = mock_mcp
        
        mock_response_gen = Mock()
        mock_response_gen_class.return_value = mock_response_gen
        
        mock_tts = Mock()
        mock_tts.is_speaking.return_value = False
        mock_tts_class.return_value = mock_tts
        
        # Create system
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        system = InclusiveCitizenSystem(config)
        system.start()
        
        # Simulate wake-word detection
        system._on_wake_word_detected()
        
        # Verify system requested repeat
        mock_tts.speak.assert_called()
        speak_calls = [call[0][0] for call in mock_tts.speak.call_args_list]
        assert any("repeat" in call.lower() for call in speak_calls)
        
        # Response generator should NOT be called
        mock_response_gen.generate_response.assert_not_called()
        
        # System should return to idle
        assert system.state.current_state == "idle"
        
        system.stop()


class TestDocumentPipeline:
    """
    Test document ingestion and retrieval pipeline.
    
    **Validates: Requirements 3.1, 3.2, 3.3, 4.1, 4.4**
    """

    
    @patch('src.system_orchestrator.WakeWordDetector')
    @patch('src.system_orchestrator.VoiceQueryProcessor')
    @patch('src.system_orchestrator.DocumentRetriever')
    @patch('src.system_orchestrator.MCPAgent')
    @patch('src.system_orchestrator.ResponseGenerator')
    @patch('src.system_orchestrator.TextToSpeechEngine')
    def test_document_retrieval_integration(
        self,
        mock_tts_class,
        mock_response_gen_class,
        mock_mcp_class,
        mock_doc_retriever_class,
        mock_voice_processor_class,
        mock_wake_word_class
    ):
        """
        Test document retrieval integration with MCP agent and response generator.
        
        **Validates: Requirements 4.1, 4.4**
        """
        # Setup mocks
        mock_wake_word = Mock()
        mock_wake_word_class.return_value = mock_wake_word
        
        mock_voice_processor = Mock()
        mock_voice_processor_class.return_value = mock_voice_processor
        
        # Mock document retriever with search results
        mock_doc_retriever = Mock()
        mock_chunks = [
            DocumentChunk(
                text="Small businesses with annual revenue below RM500,000 are taxed at 15%.",
                source="2024_Budget.pdf",
                page_number=12,
                chunk_index=5,
                similarity_score=0.85
            ),
            DocumentChunk(
                text="Tax incentives are available for technology startups.",
                source="2024_Budget.pdf",
                page_number=13,
                chunk_index=6,
                similarity_score=0.72
            )
        ]
        mock_doc_retriever.search.return_value = mock_chunks
        mock_doc_retriever_class.return_value = mock_doc_retriever
        
        # Mock MCP agent
        mock_mcp = Mock()
        mock_tool_result = Mock()
        mock_tool_result.success = True
        mock_tool_result.content = "Found 2 relevant chunks about tax rates"
        mock_mcp.handle_tool_call.return_value = mock_tool_result
        mock_mcp_class.return_value = mock_mcp
        
        # Mock response generator
        mock_response_gen = Mock()
        mock_response_gen.generate_response.return_value = "Based on the 2024 Budget, small businesses are taxed at 15%."
        mock_response_gen_class.return_value = mock_response_gen
        
        mock_tts = Mock()
        mock_tts.is_speaking.return_value = False
        mock_tts_class.return_value = mock_tts
        
        # Create system
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        system = InclusiveCitizenSystem(config)
        
        # Process a query directly
        system.handle_query("What is the tax rate for small businesses?")
        
        # Verify response generator was called
        mock_response_gen.generate_response.assert_called_once()
        
        # Verify response was delivered via TTS
        mock_tts.speak.assert_called_once()
        
        # Verify state tracking
        assert system.state.last_query is not None
        assert system.state.last_response is not None
        assert system.state.current_state == "idle"


class TestErrorRecovery:
    """
    Test error recovery scenarios across components.
    
    **Validates: Requirements 7.1, 7.2, 7.3, 7.4**
    """

    
    @patch('src.system_orchestrator.WakeWordDetector')
    @patch('src.system_orchestrator.VoiceQueryProcessor')
    @patch('src.system_orchestrator.DocumentRetriever')
    @patch('src.system_orchestrator.MCPAgent')
    @patch('src.system_orchestrator.ResponseGenerator')
    @patch('src.system_orchestrator.TextToSpeechEngine')
    def test_transcription_error_recovery(
        self,
        mock_tts_class,
        mock_response_gen_class,
        mock_mcp_class,
        mock_doc_retriever_class,
        mock_voice_processor_class,
        mock_wake_word_class
    ):
        """
        Test error recovery when transcription fails.
        
        **Validates: Requirement 7.1**
        """
        # Setup mocks
        mock_wake_word = Mock()
        mock_wake_word_class.return_value = mock_wake_word
        
        mock_voice_processor = Mock()
        mock_voice_processor.record_query.return_value = b"audio_data"
        mock_voice_processor.transcribe.side_effect = Exception("Transcription failed")
        mock_voice_processor_class.return_value = mock_voice_processor
        
        mock_doc_retriever = Mock()
        mock_doc_retriever_class.return_value = mock_doc_retriever
        
        mock_mcp = Mock()
        mock_mcp_class.return_value = mock_mcp
        
        mock_response_gen = Mock()
        mock_response_gen_class.return_value = mock_response_gen
        
        mock_tts = Mock()
        mock_tts.is_speaking.return_value = False
        mock_tts_class.return_value = mock_tts
        
        # Create system
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        system = InclusiveCitizenSystem(config)
        system.start()
        
        # Simulate wake-word detection
        system._on_wake_word_detected()
        
        # Verify error feedback was provided
        mock_tts.speak.assert_called()
        speak_calls = [call[0][0] for call in mock_tts.speak.call_args_list]
        assert any("repeat" in call.lower() for call in speak_calls)
        
        # System should return to idle
        assert system.state.current_state == "idle"
        
        # Error count should be incremented
        assert system.state.error_count > 0
        
        system.stop()
    
    @patch('src.system_orchestrator.WakeWordDetector')
    @patch('src.system_orchestrator.VoiceQueryProcessor')
    @patch('src.system_orchestrator.DocumentRetriever')
    @patch('src.system_orchestrator.MCPAgent')
    @patch('src.system_orchestrator.ResponseGenerator')
    @patch('src.system_orchestrator.TextToSpeechEngine')
    def test_no_search_results_recovery(
        self,
        mock_tts_class,
        mock_response_gen_class,
        mock_mcp_class,
        mock_doc_retriever_class,
        mock_voice_processor_class,
        mock_wake_word_class
    ):
        """
        Test error recovery when no search results are found.
        
        **Validates: Requirement 7.2**
        """
        # Setup mocks
        mock_wake_word = Mock()
        mock_wake_word_class.return_value = mock_wake_word
        
        mock_voice_processor = Mock()
        mock_voice_processor_class.return_value = mock_voice_processor
        
        mock_doc_retriever = Mock()
        mock_doc_retriever.search.return_value = []  # No results
        mock_doc_retriever_class.return_value = mock_doc_retriever
        
        mock_mcp = Mock()
        mock_mcp_class.return_value = mock_mcp
        
        mock_response_gen = Mock()
        mock_response_gen.generate_response.return_value = "Sorry, I couldn't find information about that in the documents."
        mock_response_gen_class.return_value = mock_response_gen
        
        mock_tts = Mock()
        mock_tts.is_speaking.return_value = False
        mock_tts_class.return_value = mock_tts
        
        # Create system
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        system = InclusiveCitizenSystem(config)
        
        # Process query
        system.handle_query("What is the weather forecast?")
        
        # Verify response indicates no results
        mock_tts.speak.assert_called_once()
        response_text = mock_tts.speak.call_args[0][0]
        assert "couldn't find" in response_text.lower() or "not available" in response_text.lower()
        
        # System should return to idle
        assert system.state.current_state == "idle"

    
    @patch('src.system_orchestrator.WakeWordDetector')
    @patch('src.system_orchestrator.VoiceQueryProcessor')
    @patch('src.system_orchestrator.DocumentRetriever')
    @patch('src.system_orchestrator.MCPAgent')
    @patch('src.system_orchestrator.ResponseGenerator')
    @patch('src.system_orchestrator.TextToSpeechEngine')
    def test_response_timeout_recovery(
        self,
        mock_tts_class,
        mock_response_gen_class,
        mock_mcp_class,
        mock_doc_retriever_class,
        mock_voice_processor_class,
        mock_wake_word_class
    ):
        """
        Test error recovery when response generation times out.
        
        **Validates: Requirement 7.3**
        """
        from src.response_generator import TimeoutError as ResponseTimeoutError
        
        # Setup mocks
        mock_wake_word = Mock()
        mock_wake_word_class.return_value = mock_wake_word
        
        mock_voice_processor = Mock()
        mock_voice_processor_class.return_value = mock_voice_processor
        
        mock_doc_retriever = Mock()
        mock_doc_retriever_class.return_value = mock_doc_retriever
        
        mock_mcp = Mock()
        mock_mcp_class.return_value = mock_mcp
        
        mock_response_gen = Mock()
        mock_response_gen.generate_response.side_effect = ResponseTimeoutError("Response generation timeout")
        mock_response_gen_class.return_value = mock_response_gen
        
        mock_tts = Mock()
        mock_tts.is_speaking.return_value = False
        mock_tts_class.return_value = mock_tts
        
        # Create system
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        system = InclusiveCitizenSystem(config)
        
        # Process query
        system.handle_query("Complex query that times out")
        
        # Verify timeout feedback was provided
        mock_tts.speak.assert_called()
        speak_calls = [call[0][0] for call in mock_tts.speak.call_args_list]
        assert any("too long" in call.lower() or "timeout" in call.lower() for call in speak_calls)
        
        # System should return to idle
        assert system.state.current_state == "idle"
        
        # Error count should be incremented
        assert system.state.error_count > 0
    
    @patch('src.system_orchestrator.WakeWordDetector')
    @patch('src.system_orchestrator.VoiceQueryProcessor')
    @patch('src.system_orchestrator.DocumentRetriever')
    @patch('src.system_orchestrator.MCPAgent')
    @patch('src.system_orchestrator.ResponseGenerator')
    @patch('src.system_orchestrator.TextToSpeechEngine')
    def test_mcp_connection_error_recovery(
        self,
        mock_tts_class,
        mock_response_gen_class,
        mock_mcp_class,
        mock_doc_retriever_class,
        mock_voice_processor_class,
        mock_wake_word_class
    ):
        """
        Test error recovery when MCP agent connection fails.
        
        **Validates: Requirement 7.4**
        """
        # Setup mocks
        mock_wake_word = Mock()
        mock_wake_word_class.return_value = mock_wake_word
        
        mock_voice_processor = Mock()
        mock_voice_processor_class.return_value = mock_voice_processor
        
        mock_doc_retriever = Mock()
        mock_doc_retriever_class.return_value = mock_doc_retriever
        
        mock_mcp = Mock()
        mock_mcp_class.return_value = mock_mcp
        
        mock_response_gen = Mock()
        mock_response_gen.generate_response.side_effect = ConnectionError("MCP connection failed")
        mock_response_gen_class.return_value = mock_response_gen
        
        mock_tts = Mock()
        mock_tts.is_speaking.return_value = False
        mock_tts_class.return_value = mock_tts
        
        # Create system
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        system = InclusiveCitizenSystem(config)
        
        # Process query
        system.handle_query("Test query")
        
        # Verify technical error feedback was provided
        mock_tts.speak.assert_called()
        speak_calls = [call[0][0] for call in mock_tts.speak.call_args_list]
        assert any("technical" in call.lower() for call in speak_calls)
        
        # System should return to idle
        assert system.state.current_state == "idle"
        
        # Error count should be incremented
        assert system.state.error_count > 0


class TestStateTransitions:
    """
    Test state transitions across multiple queries.
    
    **Validates: Requirements 6.5, 8.1**
    """

    
    @patch('src.system_orchestrator.WakeWordDetector')
    @patch('src.system_orchestrator.VoiceQueryProcessor')
    @patch('src.system_orchestrator.DocumentRetriever')
    @patch('src.system_orchestrator.MCPAgent')
    @patch('src.system_orchestrator.ResponseGenerator')
    @patch('src.system_orchestrator.TextToSpeechEngine')
    def test_state_transitions_multiple_queries(
        self,
        mock_tts_class,
        mock_response_gen_class,
        mock_mcp_class,
        mock_doc_retriever_class,
        mock_voice_processor_class,
        mock_wake_word_class
    ):
        """
        Test state transitions across multiple query cycles.
        
        **Validates: Requirements 6.5, 8.1**
        """
        # Setup mocks
        mock_wake_word = Mock()
        mock_wake_word_class.return_value = mock_wake_word
        
        mock_voice_processor = Mock()
        mock_voice_processor_class.return_value = mock_voice_processor
        
        mock_doc_retriever = Mock()
        mock_doc_retriever_class.return_value = mock_doc_retriever
        
        mock_mcp = Mock()
        mock_mcp_class.return_value = mock_mcp
        
        mock_response_gen = Mock()
        mock_response_gen.generate_response.side_effect = [
            "Response 1",
            "Response 2",
            "Response 3"
        ]
        mock_response_gen_class.return_value = mock_response_gen
        
        mock_tts = Mock()
        mock_tts.is_speaking.return_value = False
        mock_tts_class.return_value = mock_tts
        
        # Create system
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        system = InclusiveCitizenSystem(config)
        system.start()
        
        # Initial state should be idle
        assert system.state.current_state == "idle"
        
        # Process first query
        system.handle_query("Query 1")
        assert system.state.current_state == "idle"  # Returns to idle after processing
        assert system.state.last_query is not None
        first_query = system.state.last_query
        
        # Process second query
        system.handle_query("Query 2")
        assert system.state.current_state == "idle"
        assert system.state.last_query is not None
        assert system.state.last_query != first_query  # New query
        
        # Process third query
        system.handle_query("Query 3")
        assert system.state.current_state == "idle"
        
        # Verify all queries were processed
        assert mock_response_gen.generate_response.call_count == 3
        assert mock_tts.speak.call_count == 3
        
        system.stop()
    
    @patch('src.system_orchestrator.WakeWordDetector')
    @patch('src.system_orchestrator.VoiceQueryProcessor')
    @patch('src.system_orchestrator.DocumentRetriever')
    @patch('src.system_orchestrator.MCPAgent')
    @patch('src.system_orchestrator.ResponseGenerator')
    @patch('src.system_orchestrator.TextToSpeechEngine')
    def test_state_transitions_with_errors(
        self,
        mock_tts_class,
        mock_response_gen_class,
        mock_mcp_class,
        mock_doc_retriever_class,
        mock_voice_processor_class,
        mock_wake_word_class
    ):
        """
        Test state transitions when errors occur during processing.
        
        System should return to idle state after errors.
        """
        # Setup mocks
        mock_wake_word = Mock()
        mock_wake_word_class.return_value = mock_wake_word
        
        mock_voice_processor = Mock()
        mock_voice_processor_class.return_value = mock_voice_processor
        
        mock_doc_retriever = Mock()
        mock_doc_retriever_class.return_value = mock_doc_retriever
        
        mock_mcp = Mock()
        mock_mcp_class.return_value = mock_mcp
        
        mock_response_gen = Mock()
        mock_response_gen.generate_response.side_effect = [
            Exception("Error 1"),
            "Success response",
            Exception("Error 2")
        ]
        mock_response_gen_class.return_value = mock_response_gen
        
        mock_tts = Mock()
        mock_tts.is_speaking.return_value = False
        mock_tts_class.return_value = mock_tts
        
        # Create system
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        system = InclusiveCitizenSystem(config)
        
        # Process query with error
        system.handle_query("Query 1")
        assert system.state.current_state == "idle"  # Returns to idle after error
        assert system.state.error_count == 1
        
        # Process successful query
        system.handle_query("Query 2")
        assert system.state.current_state == "idle"
        
        # Process another query with error
        system.handle_query("Query 3")
        assert system.state.current_state == "idle"
        assert system.state.error_count == 2


class TestSystemInitializationShutdown:
    """
    Test system initialization and shutdown.
    
    **Validates: Requirements 8.1, 8.2, 8.3, 8.4, 8.5**
    """

    
    @patch('src.system_orchestrator.WakeWordDetector')
    @patch('src.system_orchestrator.VoiceQueryProcessor')
    @patch('src.system_orchestrator.DocumentRetriever')
    @patch('src.system_orchestrator.MCPAgent')
    @patch('src.system_orchestrator.ResponseGenerator')
    @patch('src.system_orchestrator.TextToSpeechEngine')
    def test_successful_initialization(
        self,
        mock_tts_class,
        mock_response_gen_class,
        mock_mcp_class,
        mock_doc_retriever_class,
        mock_voice_processor_class,
        mock_wake_word_class
    ):
        """
        Test successful system initialization with all components.
        
        **Validates: Requirements 8.1, 8.2, 8.3, 8.4**
        """
        # Setup mocks
        mock_wake_word_class.return_value = Mock()
        mock_voice_processor_class.return_value = Mock()
        mock_doc_retriever_class.return_value = Mock()
        mock_mcp_class.return_value = Mock()
        mock_response_gen_class.return_value = Mock()
        mock_tts_class.return_value = Mock()
        
        # Create system
        config = SystemConfig(
            porcupine_access_key="test_key_123",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        system = InclusiveCitizenSystem(config)
        
        # Verify all components initialized
        assert len(system.component_statuses) == 6
        assert all(status.initialized for status in system.component_statuses)
        
        # Verify component names
        component_names = [status.component_name for status in system.component_statuses]
        assert "Wake-Word Detector" in component_names
        assert "Voice Query Processor" in component_names
        assert "Document Retriever" in component_names
        assert "MCP Agent" in component_names
        assert "Response Generator" in component_names
        assert "Text-to-Speech Engine" in component_names
        
        # Verify initial state
        assert system.state.current_state == "idle"
        assert system.state.error_count == 0
    
    @patch('src.system_orchestrator.WakeWordDetector')
    @patch('src.system_orchestrator.VoiceQueryProcessor')
    @patch('src.system_orchestrator.DocumentRetriever')
    @patch('src.system_orchestrator.MCPAgent')
    @patch('src.system_orchestrator.ResponseGenerator')
    @patch('src.system_orchestrator.TextToSpeechEngine')
    def test_initialization_from_config_file(
        self,
        mock_tts_class,
        mock_response_gen_class,
        mock_mcp_class,
        mock_doc_retriever_class,
        mock_voice_processor_class,
        mock_wake_word_class
    ):
        """
        Test system initialization from YAML config file.
        
        **Validates: Requirement 8.1**
        """
        # Setup mocks
        mock_wake_word_class.return_value = Mock()
        mock_voice_processor_class.return_value = Mock()
        mock_doc_retriever_class.return_value = Mock()
        mock_mcp_class.return_value = Mock()
        mock_response_gen_class.return_value = Mock()
        mock_tts_class.return_value = Mock()
        
        # Create temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            config_data = {
                'porcupine': {'access_key': 'test_key_from_file'},
                'chromadb': {'path': './test_chroma'},
                'language_model': {'model_name': 'test-model'},
                'documents': {'directory': './test_docs'},
                'tts': {'language': 'ms-MY'},
                'logging': {'level': 'INFO'}
            }
            yaml.dump(config_data, f)
            config_path = f.name
        
        try:
            # Load system from config file
            system = InclusiveCitizenSystem.from_config_file(config_path)
            
            # Verify config was loaded correctly
            assert system.config.porcupine_access_key == 'test_key_from_file'
            assert system.config.model_name == 'test-model'
            
            # Verify all components initialized
            assert all(status.initialized for status in system.component_statuses)
            
        finally:
            Path(config_path).unlink()
    
    @patch('src.system_orchestrator.WakeWordDetector')
    @patch('src.system_orchestrator.VoiceQueryProcessor')
    @patch('src.system_orchestrator.DocumentRetriever')
    @patch('src.system_orchestrator.MCPAgent')
    @patch('src.system_orchestrator.ResponseGenerator')
    @patch('src.system_orchestrator.TextToSpeechEngine')
    def test_graceful_shutdown(
        self,
        mock_tts_class,
        mock_response_gen_class,
        mock_mcp_class,
        mock_doc_retriever_class,
        mock_voice_processor_class,
        mock_wake_word_class
    ):
        """
        Test graceful system shutdown.
        
        **Validates: Requirement 8.1**
        """
        # Setup mocks
        mock_wake_word = Mock()
        mock_wake_word_class.return_value = mock_wake_word
        
        mock_voice_processor = Mock()
        mock_voice_processor_class.return_value = mock_voice_processor
        
        mock_doc_retriever = Mock()
        mock_doc_retriever_class.return_value = mock_doc_retriever
        
        mock_mcp = Mock()
        mock_mcp_class.return_value = mock_mcp
        
        mock_response_gen = Mock()
        mock_response_gen_class.return_value = mock_response_gen
        
        mock_tts = Mock()
        mock_tts.is_speaking.return_value = True  # Simulate ongoing speech
        mock_tts_class.return_value = mock_tts
        
        # Create and start system
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        system = InclusiveCitizenSystem(config)
        system.start()
        
        assert system._running is True
        
        # Stop system
        system.stop()
        
        # Verify shutdown actions
        mock_wake_word.stop_listening.assert_called_once()
        mock_tts.stop.assert_called_once()  # Should stop ongoing speech
        
        assert system._running is False
        assert system.state.current_state == "idle"
    
    def test_initialization_failure_missing_access_key(self):
        """
        Test initialization fails with missing Porcupine access key.
        
        **Validates: Requirement 8.5**
        """
        with pytest.raises(ValueError, match="Porcupine access key"):
            config = SystemConfig(
                porcupine_access_key="",
                chroma_db_path="./test_chroma",
                model_name="test-model",
                documents_directory="./test_docs",
                tts_language="ms-MY",
                log_level="INFO"
            )


class TestWakeWordInterruption:
    """
    Test wake-word interruption during TTS playback.
    
    **Validates: Requirement 6.4**
    """

    
    @patch('src.system_orchestrator.WakeWordDetector')
    @patch('src.system_orchestrator.VoiceQueryProcessor')
    @patch('src.system_orchestrator.DocumentRetriever')
    @patch('src.system_orchestrator.MCPAgent')
    @patch('src.system_orchestrator.ResponseGenerator')
    @patch('src.system_orchestrator.TextToSpeechEngine')
    def test_wake_word_interrupts_tts_playback(
        self,
        mock_tts_class,
        mock_response_gen_class,
        mock_mcp_class,
        mock_doc_retriever_class,
        mock_voice_processor_class,
        mock_wake_word_class
    ):
        """
        Test that wake-word detection interrupts ongoing TTS playback.
        
        **Validates: Requirement 6.4**
        """
        # Setup mocks
        mock_wake_word = Mock()
        mock_wake_word_class.return_value = mock_wake_word
        
        mock_voice_processor = Mock()
        mock_transcription = TranscriptionResult(
            text="New query",
            confidence=0.95,
            language="en"
        )
        mock_voice_processor.record_query.return_value = b"audio_data"
        mock_voice_processor.transcribe.return_value = mock_transcription
        mock_voice_processor.is_confident.return_value = True
        mock_voice_processor_class.return_value = mock_voice_processor
        
        mock_doc_retriever = Mock()
        mock_doc_retriever_class.return_value = mock_doc_retriever
        
        mock_mcp = Mock()
        mock_mcp_class.return_value = mock_mcp
        
        mock_response_gen = Mock()
        mock_response_gen.generate_response.return_value = "New response"
        mock_response_gen_class.return_value = mock_response_gen
        
        mock_tts = Mock()
        # First call: is_speaking returns True (simulating ongoing speech)
        # Subsequent calls: return False
        mock_tts.is_speaking.side_effect = [True, False, False, False]
        mock_tts_class.return_value = mock_tts
        
        # Create system
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        system = InclusiveCitizenSystem(config)
        system.start()
        
        # Simulate wake-word detection while TTS is speaking
        system._on_wake_word_detected()
        
        # Verify TTS was stopped
        mock_tts.stop.assert_called()
        
        # Verify new query was processed
        mock_voice_processor.record_query.assert_called_once()
        mock_response_gen.generate_response.assert_called_once()
        
        system.stop()
    
    @patch('src.system_orchestrator.WakeWordDetector')
    @patch('src.system_orchestrator.VoiceQueryProcessor')
    @patch('src.system_orchestrator.DocumentRetriever')
    @patch('src.system_orchestrator.MCPAgent')
    @patch('src.system_orchestrator.ResponseGenerator')
    @patch('src.system_orchestrator.TextToSpeechEngine')
    def test_wake_word_during_idle_no_interruption(
        self,
        mock_tts_class,
        mock_response_gen_class,
        mock_mcp_class,
        mock_doc_retriever_class,
        mock_voice_processor_class,
        mock_wake_word_class
    ):
        """
        Test wake-word detection when system is idle (not speaking).
        
        Should not call stop() on TTS engine.
        """
        # Setup mocks
        mock_wake_word = Mock()
        mock_wake_word_class.return_value = mock_wake_word
        
        mock_voice_processor = Mock()
        mock_transcription = TranscriptionResult(
            text="Query",
            confidence=0.95,
            language="en"
        )
        mock_voice_processor.record_query.return_value = b"audio_data"
        mock_voice_processor.transcribe.return_value = mock_transcription
        mock_voice_processor.is_confident.return_value = True
        mock_voice_processor_class.return_value = mock_voice_processor
        
        mock_doc_retriever = Mock()
        mock_doc_retriever_class.return_value = mock_doc_retriever
        
        mock_mcp = Mock()
        mock_mcp_class.return_value = mock_mcp
        
        mock_response_gen = Mock()
        mock_response_gen.generate_response.return_value = "Response"
        mock_response_gen_class.return_value = mock_response_gen
        
        mock_tts = Mock()
        mock_tts.is_speaking.return_value = False  # Not speaking
        mock_tts_class.return_value = mock_tts
        
        # Create system
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        system = InclusiveCitizenSystem(config)
        system.start()
        
        # Simulate wake-word detection when idle
        system._on_wake_word_detected()
        
        # Verify TTS stop was NOT called (since not speaking)
        mock_tts.stop.assert_not_called()
        
        # Verify query was still processed
        mock_voice_processor.record_query.assert_called_once()
        
        system.stop()


class TestPrivacyAndLocalProcessing:
    """
    Test privacy controls and local processing verification.
    
    **Validates: Requirements 9.1, 9.2, 9.3**
    """
    
    @patch('src.system_orchestrator.WakeWordDetector')
    @patch('src.system_orchestrator.VoiceQueryProcessor')
    @patch('src.system_orchestrator.DocumentRetriever')
    @patch('src.system_orchestrator.MCPAgent')
    @patch('src.system_orchestrator.ResponseGenerator')
    @patch('src.system_orchestrator.TextToSpeechEngine')
    def test_query_content_not_logged_plaintext(
        self,
        mock_tts_class,
        mock_response_gen_class,
        mock_mcp_class,
        mock_doc_retriever_class,
        mock_voice_processor_class,
        mock_wake_word_class
    ):
        """
        Test that query content is not logged in plain text.
        
        **Validates: Requirement 9.3**
        """
        # Setup mocks
        mock_wake_word = Mock()
        mock_wake_word_class.return_value = mock_wake_word
        
        mock_voice_processor = Mock()
        mock_voice_processor_class.return_value = mock_voice_processor
        
        mock_doc_retriever = Mock()
        mock_doc_retriever_class.return_value = mock_doc_retriever
        
        mock_mcp = Mock()
        mock_mcp_class.return_value = mock_mcp
        
        mock_response_gen = Mock()
        mock_response_gen.generate_response.return_value = "Response"
        mock_response_gen_class.return_value = mock_response_gen
        
        mock_tts = Mock()
        mock_tts.is_speaking.return_value = False
        mock_tts_class.return_value = mock_tts
        
        # Create system
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        system = InclusiveCitizenSystem(config)
        
        # Process query with sensitive content
        sensitive_query = "What is my personal tax information?"
        
        # Get sanitized version
        sanitized = system._sanitize_query_for_logging(sensitive_query)
        
        # Verify query is hashed, not plain text
        assert "query_hash:" in sanitized
        assert sensitive_query not in sanitized
        assert "personal" not in sanitized
        assert "tax" not in sanitized
    
    @patch('src.system_orchestrator.WakeWordDetector')
    @patch('src.system_orchestrator.VoiceQueryProcessor')
    @patch('src.system_orchestrator.DocumentRetriever')
    @patch('src.system_orchestrator.MCPAgent')
    @patch('src.system_orchestrator.ResponseGenerator')
    @patch('src.system_orchestrator.TextToSpeechEngine')
    def test_local_processing_verification(
        self,
        mock_tts_class,
        mock_response_gen_class,
        mock_mcp_class,
        mock_doc_retriever_class,
        mock_voice_processor_class,
        mock_wake_word_class
    ):
        """
        Test verification that all processing is local.
        
        **Validates: Requirement 9.1**
        """
        # Setup mocks with local model attributes
        mock_wake_word = Mock()
        mock_wake_word_class.return_value = mock_wake_word
        
        mock_voice_processor = Mock()
        mock_voice_processor.model = Mock()  # Has local model
        mock_voice_processor_class.return_value = mock_voice_processor
        
        mock_doc_retriever = Mock()
        mock_doc_retriever.chroma_db_path = "./test_chroma"  # Local path
        mock_doc_retriever.embedding_model = Mock()  # Has local embedding model
        mock_doc_retriever_class.return_value = mock_doc_retriever
        
        mock_mcp = Mock()
        mock_mcp_class.return_value = mock_mcp
        
        mock_response_gen = Mock()
        mock_response_gen.model = Mock()  # Has local model
        mock_response_gen_class.return_value = mock_response_gen
        
        mock_tts = Mock()
        mock_tts_class.return_value = mock_tts
        
        # Create system
        config = SystemConfig(
            porcupine_access_key="test_key",
            chroma_db_path="./test_chroma",
            model_name="test-model",
            documents_directory="./test_docs",
            tts_language="ms-MY",
            log_level="INFO"
        )
        
        system = InclusiveCitizenSystem(config)
        
        # Verify local processing
        is_local = system.verify_local_processing()
        assert is_local is True
