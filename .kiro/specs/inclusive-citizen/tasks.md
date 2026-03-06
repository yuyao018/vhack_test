# Implementation Plan: The Inclusive Citizen

## Overview

This implementation plan breaks down the voice-activated accessibility system into discrete coding tasks. The system will be built incrementally, starting with core infrastructure, then implementing each component (wake-word detection, voice processing, document retrieval, MCP agent, response generation, and TTS), followed by system orchestration and comprehensive testing.

Each task builds on previous work, with property-based tests integrated throughout to validate correctness properties early. The implementation uses Python with the technology stack specified in the design: Picovoice Porcupine, Whisper, ChromaDB, Gemma-SEA-LION-v4-4B-VL, and the Python MCP SDK.

## Tasks

- [x] 1. Set up project structure and core dependencies
  - Create directory structure: `src/`, `tests/`, `config/`, `data/documents/`, `data/chroma_db/`
  - Create `requirements.txt` with dependencies: pvporcupine, openai-whisper, chromadb, sentence-transformers, transformers, torch, pyttsx3, pypdf2, hypothesis, pytest
  - Create `config/settings.yaml` template with placeholders for Porcupine access key, ChromaDB path, model names, and system parameters
  - Create `src/__init__.py` and basic package structure
  - _Requirements: 8.1, 8.2, 8.3_

- [x] 2. Implement data models and type definitions
  - Create `src/models.py` with all dataclass definitions from design: AudioFrame, TranscriptionResult, DocumentChunk, Query, Response, SystemState, SystemConfig, ComponentStatus, ErrorLog, PDFDocument, TextChunk, Embedding, SearchResult, ToolResult
  - Add type hints and validation logic for each model
  - _Requirements: 8.1_

- [ ]* 2.1 Write property test for data models
  - **Property 23: Configuration validation detects issues**
  - **Validates: Requirements 8.2, 8.3**

- [ ] 3. Implement Document Retriever component
  - [x] 3.1 Create `src/document_retriever.py` with DocumentRetriever class
    - Implement `__init__` to initialize ChromaDB client and sentence-transformers embedding model
    - Implement PDF text extraction using PyPDF2
    - Implement text chunking with 512 token segments and 50 token overlap
    - Implement `ingest_document` method to process PDFs and store embeddings
    - Implement `search` method for semantic similarity search with top_k=5 and min_similarity=0.6
    - Implement `update_document` method for re-indexing
    - _Requirements: 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 3.7, 4.3, 4.4_

- [ ]* 3.2 Write property test for text chunking
  - **Property 8: Text chunking maintains overlap**
  - **Validates: Requirements 3.3**

- [ ]* 3.3 Write property test for chunk metadata
  - **Property 9: Stored chunks include required metadata**
  - **Validates: Requirements 3.6**

- [ ]* 3.4 Write property test for document updates
  - **Property 10: Document updates trigger re-indexing**
  - **Validates: Requirements 3.7**

- [ ]* 3.5 Write property test for search result validity
  - **Property 12: Search results meet validity constraints**
  - **Validates: Requirements 4.4, 4.5**

- [ ]* 3.6 Write property test for low similarity handling
  - **Property 13: Low similarity returns empty results**
  - **Validates: Requirements 4.6**

- [ ]* 3.7 Write unit tests for Document Retriever
  - Test PDF ingestion with sample documents
  - Test search with known queries
  - Test edge cases: empty PDFs, corrupted files, no results
  - _Requirements: 3.1, 3.2, 3.3, 4.3_

- [ ] 4. Implement MCP Agent component
  - [x] 4.1 Create `src/mcp_agent.py` with MCPAgent class
    - Implement `__init__` to initialize MCP server with document retriever
    - Implement `register_tools` following MCP specification with search_documents tool definition
    - Implement `handle_tool_call` to process tool invocations from LLM
    - Implement `search_documents_tool` to invoke document retriever and format results
    - Add error handling for connection failures and tool call errors
    - _Requirements: 4.1, 4.2, 4.5, 4.7, 7.4_

- [ ]* 4.2 Write property test for search invocation
  - **Property 11: Search requests invoke retriever**
  - **Validates: Requirements 4.2**

- [ ]* 4.3 Write property test for connection failures
  - **Property 21: Connection failures logged and reported**
  - **Validates: Requirements 7.4**

- [ ]* 4.4 Write unit tests for MCP Agent
  - Test tool registration
  - Test tool invocation with valid queries
  - Test error handling for retriever failures
  - _Requirements: 4.1, 4.2, 4.7_

- [x] 5. Checkpoint - Ensure document retrieval pipeline works
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 6. Implement Response Generator component
  - [x] 6.1 Create `src/response_generator.py` with ResponseGenerator class
    - Implement `__init__` to load Gemma-SEA-LION-v4-4B-VL model and connect to MCP agent
    - Implement `generate_response` to invoke LLM with tool calling capability
    - Implement response synthesis from retrieved document chunks
    - Implement `format_with_dialect` to apply Malaysian dialect expressions
    - Implement `truncate_response` to enforce 150-word limit
    - Add source citation logic to include document names
    - Add handling for insufficient information scenarios
    - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.5, 5.6, 5.7_

- [ ]* 6.2 Write property test for response length limit
  - **Property 14: Response length limit enforced**
  - **Validates: Requirements 5.4**

- [ ]* 6.3 Write property test for unavailable information
  - **Property 15: Unavailable information acknowledged**
  - **Validates: Requirements 5.6, 7.2**

- [ ]* 6.4 Write property test for source citations
  - **Property 16: Responses cite sources**
  - **Validates: Requirements 5.7**

- [ ]* 6.5 Write unit tests for Response Generator
  - Test response generation with sample queries and retrieved chunks
  - Test dialect formatting with Malaysian expressions
  - Test truncation with long responses
  - Test handling of empty search results
  - _Requirements: 5.1, 5.2, 5.3, 5.4, 5.6_

- [ ] 7. Implement Voice Query Processor component
  - [x] 7.1 Create `src/voice_query_processor.py` with VoiceQueryProcessor class
    - Implement `__init__` to load Whisper speech-to-text model
    - Implement `record_query` to capture audio with max_duration=30s and pause_threshold=2.0s
    - Implement pause detection logic using audio amplitude analysis
    - Implement `transcribe` method to convert audio to text with confidence scoring
    - Implement `is_confident` method to check confidence threshold of 0.7
    - Add error handling for transcription failures
    - _Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6_

- [ ]* 7.2 Write property test for activation recording
  - **Property 3: Activation initiates recording**
  - **Validates: Requirements 2.1**

- [ ]* 7.3 Write property test for duration limit
  - **Property 4: Recording respects duration limit**
  - **Validates: Requirements 2.2**

- [ ]* 7.4 Write property test for pause detection
  - **Property 5: Pause detection stops recording**
  - **Validates: Requirements 2.3**

- [ ]* 7.5 Write property test for low confidence handling
  - **Property 6: Low confidence triggers repeat request**
  - **Validates: Requirements 2.5**

- [ ]* 7.6 Write property test for transcription failures
  - **Property 7: Transcription failure provides error feedback**
  - **Validates: Requirements 2.6**

- [ ]* 7.7 Write property test for transcription error notification
  - **Property 20: Transcription errors trigger user notification**
  - **Validates: Requirements 7.1**

- [ ]* 7.8 Write unit tests for Voice Query Processor
  - Test recording with sample audio
  - Test pause detection with silent audio segments
  - Test transcription with known audio samples
  - Test confidence scoring with various quality inputs
  - _Requirements: 2.1, 2.2, 2.3, 2.4_

- [ ] 8. Implement Wake-Word Detector component
  - [x] 8.1 Create `src/wake_word_detector.py` with WakeWordDetector class
    - Implement `__init__` to initialize Picovoice Porcupine with access key and sensitivity=0.5
    - Implement `start_listening` to begin continuous audio monitoring
    - Implement `stop_listening` to stop monitoring
    - Implement `on_wake_word_detected` callback registration
    - Implement noise level measurement and sensitivity adjustment for levels > 80 decibels
    - Add audio feedback playback on wake-word detection
    - _Requirements: 1.1, 1.2, 1.3, 1.4, 1.5_

- [ ]* 8.2 Write property test for audio feedback
  - **Property 1: Wake-word detection triggers audio feedback**
  - **Validates: Requirements 1.3**

- [ ]* 8.3 Write property test for noise adjustment
  - **Property 2: Noise level adjusts sensitivity**
  - **Validates: Requirements 1.4**

- [ ]* 8.4 Write unit tests for Wake-Word Detector
  - Test wake-word detection with sample "Halo Citizen" audio
  - Test callback invocation
  - Test sensitivity adjustment with high noise levels
  - Test start/stop listening lifecycle
  - _Requirements: 1.1, 1.2, 1.3, 1.4_

- [ ] 9. Implement Text-to-Speech Engine component
  - [x] 9.1 Create `src/tts_engine.py` with TextToSpeechEngine class
    - Implement `__init__` to initialize pyttsx3 with language="ms-MY"
    - Implement `speak` method to convert text to speech and play audio
    - Implement `stop` method to interrupt playback
    - Implement `is_speaking` method to check playback status
    - Add support for interruptible playback
    - _Requirements: 6.1, 6.2, 6.3, 6.4_

- [ ]* 9.2 Write property test for response TTS trigger
  - **Property 17: Response generation triggers TTS**
  - **Validates: Requirements 6.1**

- [ ]* 9.3 Write property test for wake-word interruption
  - **Property 18: Wake-word interrupts audio playback**
  - **Validates: Requirements 6.4**

- [ ]* 9.4 Write property test for playback completion
  - **Property 19: Playback completion returns to listening**
  - **Validates: Requirements 6.5**

- [ ]* 9.5 Write unit tests for TTS Engine
  - Test text-to-speech conversion with sample text
  - Test Bahasa Malaysia and English voice support
  - Test interruption during playback
  - Test playback status checking
  - _Requirements: 6.1, 6.2, 6.3, 6.4_

- [x] 10. Checkpoint - Ensure all components are functional
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 11. Implement System Orchestrator
  - [x] 11.1 Create `src/system_orchestrator.py` with InclusiveCitizenSystem class
    - Implement `__init__` to initialize all components from SystemConfig
    - Implement configuration loading from `config/settings.yaml`
    - Implement component initialization with validation
    - Implement `start` method to begin wake-word listening
    - Implement `stop` method for graceful shutdown
    - Implement `handle_query` to orchestrate the complete pipeline: transcription → MCP agent → response generation → TTS
    - Implement state management for transitions: idle → listening → processing → speaking → idle
    - Implement `handle_error` for logging and user feedback
    - Add initialization status display for each component
    - _Requirements: 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 6.5_

- [ ]* 11.2 Write property test for configuration validation
  - **Property 23: Configuration validation detects issues**
  - **Validates: Requirements 8.2, 8.3**

- [ ]* 11.3 Write property test for initialization failures
  - **Property 24: Initialization failures handled gracefully**
  - **Validates: Requirements 8.5**

- [ ]* 11.4 Write property test for error logging
  - **Property 22: Error logs include metadata**
  - **Validates: Requirements 7.5**

- [ ]* 11.5 Write unit tests for System Orchestrator
  - Test configuration loading with valid and invalid configs
  - Test component initialization sequence
  - Test query handling pipeline
  - Test state transitions
  - Test error handling and logging
  - _Requirements: 8.1, 8.4, 8.5, 8.6_

- [ ] 12. Implement privacy and security measures
  - [x] 12.1 Add privacy controls to system orchestrator
    - Implement audio data deletion after transcription in Voice Query Processor
    - Implement query content sanitization in logging (hash or redact query text)
    - Add validation to restrict document access to configured directory only
    - Add verification that no network calls are made during query processing
    - _Requirements: 9.1, 9.2, 9.3, 9.4, 9.5_

- [ ]* 12.2 Write property test for local processing
  - **Property 25: Local processing only**
  - **Validates: Requirements 9.1**

- [ ]* 12.3 Write property test for audio data persistence
  - **Property 26: Audio data not persisted**
  - **Validates: Requirements 9.2**

- [ ]* 12.4 Write property test for query logging
  - **Property 27: Query content not logged in plain text**
  - **Validates: Requirements 9.3**

- [ ]* 12.5 Write property test for document access restriction
  - **Property 28: Document access restricted to configured directory**
  - **Validates: Requirements 9.4**

- [ ]* 12.6 Write unit tests for privacy measures
  - Test audio deletion after transcription
  - Test query sanitization in logs
  - Test document directory restriction
  - Test absence of network calls
  - _Requirements: 9.1, 9.2, 9.3, 9.4_

- [ ] 13. Create main application entry point
  - [x] 13.1 Create `src/main.py` with application entry point
    - Implement command-line argument parsing for config file path
    - Implement main loop to start system and handle keyboard interrupts
    - Add logging configuration
    - Add graceful shutdown on SIGINT/SIGTERM
    - _Requirements: 8.1, 8.5_

- [ ]* 13.2 Write integration tests for main application
  - Test application startup and shutdown
  - Test configuration loading from file
  - Test signal handling for graceful exit
  - _Requirements: 8.1, 8.5_

- [ ] 14. Implement comprehensive error handling
  - [x] 14.1 Add error handling across all components
    - Add microphone access error handling in Wake-Word Detector
    - Add ChromaDB connection error handling in Document Retriever
    - Add model loading error handling in Response Generator and Voice Query Processor
    - Add TTS engine failure handling with text fallback
    - Add timeout handling for response generation (10 second limit)
    - Implement user-friendly error messages for all error types
    - _Requirements: 7.1, 7.2, 7.3, 7.4, 7.5_

- [ ]* 14.2 Write unit tests for error scenarios
  - Test microphone access denied
  - Test ChromaDB connection timeout
  - Test model loading failures
  - Test TTS engine failures
  - Test response generation timeout
  - _Requirements: 7.1, 7.2, 7.3, 7.4_

- [x] 15. Checkpoint - Ensure complete system integration
  - Ensure all tests pass, ask the user if questions arise.

- [ ] 16. Create end-to-end integration tests
  - [x] 16.1 Create `tests/test_integration.py` with end-to-end tests
    - Test complete query flow: wake-word → query → search → response → TTS
    - Test document ingestion and retrieval pipeline
    - Test error recovery scenarios
    - Test state transitions across multiple queries
    - Test system initialization and shutdown
    - Test wake-word interruption during TTS playback
    - _Requirements: 1.1, 2.1, 4.1, 5.1, 6.1, 6.4, 6.5_

- [ ]* 16.2 Write performance tests
  - Test wake-word activation latency (< 500ms)
  - Test document search response time (< 2 seconds)
  - Test response generation time (< 5 seconds)
  - Test end-to-end query processing (< 10 seconds for 90% of queries)
  - Test CPU usage during idle listening (< 5%)
  - Test memory footprint (< 4GB RAM)
  - _Requirements: 10.1, 10.2, 10.3, 10.4, 10.5_

- [ ] 17. Create documentation and setup instructions
  - [x] 17.1 Create `README.md` with setup and usage instructions
    - Document system requirements and dependencies
    - Document installation steps
    - Document configuration file format and required fields
    - Document how to add government PDF documents
    - Document how to run the application
    - Document troubleshooting common issues
    - _Requirements: 8.1, 8.2, 8.3_

  - [x] 17.2 Create `docs/ARCHITECTURE.md` documenting system architecture
    - Document component interactions and data flow
    - Document MCP agent architecture
    - Document error handling strategy
    - _Requirements: 4.7, 7.5_

- [x] 18. Final checkpoint - Complete system validation
  - Ensure all tests pass, ask the user if questions arise.

## Notes

- Tasks marked with `*` are optional and can be skipped for faster MVP
- Each task references specific requirements for traceability
- Property tests validate universal correctness properties from the design document
- Unit tests validate specific examples and edge cases
- Integration tests validate end-to-end system behavior
- The implementation uses Python with type hints throughout
- All AI models run locally to ensure privacy (Requirements 9.1, 9.5)
- The MCP agent architecture enables dynamic document search through tool calls
- Checkpoints ensure incremental validation at key milestones
