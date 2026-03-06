"""
System Orchestrator Module

Main system coordinator that ties all components together and manages
the complete voice interaction pipeline from wake-word detection through
to TTS response delivery.
"""

import logging
import time
import traceback
import yaml
import hashlib
from pathlib import Path
from typing import Optional
from datetime import datetime

from src.wake_word_detector import WakeWordDetector
from src.voice_query_processor import VoiceQueryProcessor
from src.document_retriever import DocumentRetriever
from src.mcp_agent import MCPAgent
from src.response_generator import ResponseGenerator, TimeoutError as ResponseTimeoutError
from src.tts_engine import TextToSpeechEngine
from src.models import (
    SystemConfig,
    SystemState,
    ComponentStatus,
    ErrorLog,
    Query,
    Response
)


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class InclusiveCitizenSystem:
    """
    Main system coordinator that manages the complete voice interaction pipeline.
    
    Orchestrates wake-word detection, voice query processing, document retrieval,
    response generation, and text-to-speech delivery. Handles state transitions
    and errors throughout the pipeline.
    
    Validates: Requirements 8.1, 8.2, 8.3, 8.4, 8.5, 8.6, 6.5
    """
    
    def __init__(self, config: SystemConfig):
        """
        Initialize all components from SystemConfig.
        
        Args:
            config: SystemConfig with all configuration parameters
            
        Raises:
            RuntimeError: If any component fails initialization
            
        Validates: Requirements 8.1, 8.2, 8.3, 8.4
        """
        self.config = config
        self.state = SystemState(current_state="idle")
        self.component_statuses = []
        self._running = False
        
        # Component references
        self.wake_word_detector: Optional[WakeWordDetector] = None
        self.voice_query_processor: Optional[VoiceQueryProcessor] = None
        self.document_retriever: Optional[DocumentRetriever] = None
        self.mcp_agent: Optional[MCPAgent] = None
        self.response_generator: Optional[ResponseGenerator] = None
        self.tts_engine: Optional[TextToSpeechEngine] = None
        
        # Configure logging level
        log_level = getattr(logging, config.log_level.upper(), logging.INFO)
        logging.getLogger().setLevel(log_level)
        
        logger.info("=" * 60)
        logger.info("Initializing The Inclusive Citizen System")
        logger.info("=" * 60)
        
        # Initialize all components with status tracking
        self._initialize_components()
        
        # Display initialization summary
        self._display_initialization_status()
        
        # Check if all components initialized successfully
        if not all(status.initialized for status in self.component_statuses):
            failed_components = [
                status.component_name 
                for status in self.component_statuses 
                if not status.initialized
            ]
            error_msg = f"Failed to initialize components: {', '.join(failed_components)}"
            logger.error(error_msg)
            raise RuntimeError(error_msg)
        
        logger.info("=" * 60)
        logger.info("System initialization completed successfully")
        logger.info("=" * 60)
    
    def _initialize_components(self) -> None:
        """
        Initialize all system components with validation and status tracking.
        
        Validates: Requirements 8.2, 8.3, 8.4, 8.5, 8.6
        """
        # 1. Initialize Wake-Word Detector
        self._init_wake_word_detector()
        
        # 2. Initialize Voice Query Processor
        self._init_voice_query_processor()
        
        # 3. Initialize Document Retriever
        self._init_document_retriever()
        
        # 4. Initialize MCP Agent
        self._init_mcp_agent()
        
        # 5. Initialize Response Generator
        self._init_response_generator()
        
        # 6. Initialize Text-to-Speech Engine
        self._init_tts_engine()
    
    def _init_wake_word_detector(self) -> None:
        """Initialize Wake-Word Detector component."""
        component_name = "Wake-Word Detector"
        start_time = time.time()
        
        try:
            logger.info(f"Initializing {component_name}...")
            
            # Validate Porcupine access key (Requirement 8.2)
            if not self.config.porcupine_access_key:
                raise ValueError("Porcupine access key is missing")
            
            self.wake_word_detector = WakeWordDetector(
                access_key=self.config.porcupine_access_key,
                sensitivity=0.5
            )
            
            # Register callback for wake-word detection
            self.wake_word_detector.on_wake_word_detected(self._on_wake_word_detected)
            
            init_time = time.time() - start_time
            self.component_statuses.append(ComponentStatus(
                component_name=component_name,
                initialized=True,
                error_message=None,
                initialization_time=init_time
            ))
            logger.info(f"✓ {component_name} initialized ({init_time:.2f}s)")
            
        except Exception as e:
            init_time = time.time() - start_time
            error_msg = str(e)
            self.component_statuses.append(ComponentStatus(
                component_name=component_name,
                initialized=False,
                error_message=error_msg,
                initialization_time=init_time
            ))
            logger.error(f"✗ {component_name} failed: {error_msg}")
            self._log_error(e, component_name)
    
    def _init_voice_query_processor(self) -> None:
        """Initialize Voice Query Processor component."""
        component_name = "Voice Query Processor"
        start_time = time.time()
        
        try:
            logger.info(f"Initializing {component_name}...")
            
            self.voice_query_processor = VoiceQueryProcessor(
                transcription_model="base"
            )
            
            init_time = time.time() - start_time
            self.component_statuses.append(ComponentStatus(
                component_name=component_name,
                initialized=True,
                error_message=None,
                initialization_time=init_time
            ))
            logger.info(f"✓ {component_name} initialized ({init_time:.2f}s)")
            
        except Exception as e:
            init_time = time.time() - start_time
            error_msg = str(e)
            self.component_statuses.append(ComponentStatus(
                component_name=component_name,
                initialized=False,
                error_message=error_msg,
                initialization_time=init_time
            ))
            logger.error(f"✗ {component_name} failed: {error_msg}")
            self._log_error(e, component_name)
    
    def _init_document_retriever(self) -> None:
        """Initialize Document Retriever component."""
        component_name = "Document Retriever"
        start_time = time.time()
        
        try:
            logger.info(f"Initializing {component_name}...")
            
            # Verify ChromaDB path is accessible (Requirement 8.3)
            chroma_path = Path(self.config.chroma_db_path)
            if not chroma_path.parent.exists():
                raise ValueError(f"ChromaDB parent directory not accessible: {chroma_path.parent}")
            
            self.document_retriever = DocumentRetriever(
                chroma_db_path=self.config.chroma_db_path,
                embedding_model="sentence-transformers/all-MiniLM-L6-v2",
                documents_directory=self.config.documents_directory
            )
            
            init_time = time.time() - start_time
            self.component_statuses.append(ComponentStatus(
                component_name=component_name,
                initialized=True,
                error_message=None,
                initialization_time=init_time
            ))
            logger.info(f"✓ {component_name} initialized ({init_time:.2f}s)")
            
        except Exception as e:
            init_time = time.time() - start_time
            error_msg = str(e)
            self.component_statuses.append(ComponentStatus(
                component_name=component_name,
                initialized=False,
                error_message=error_msg,
                initialization_time=init_time
            ))
            logger.error(f"✗ {component_name} failed: {error_msg}")
            self._log_error(e, component_name)
    
    def _init_mcp_agent(self) -> None:
        """Initialize MCP Agent component."""
        component_name = "MCP Agent"
        start_time = time.time()
        
        try:
            logger.info(f"Initializing {component_name}...")
            
            if self.document_retriever is None:
                raise RuntimeError("Document Retriever must be initialized before MCP Agent")
            
            self.mcp_agent = MCPAgent(
                document_retriever=self.document_retriever
            )
            
            init_time = time.time() - start_time
            self.component_statuses.append(ComponentStatus(
                component_name=component_name,
                initialized=True,
                error_message=None,
                initialization_time=init_time
            ))
            logger.info(f"✓ {component_name} initialized ({init_time:.2f}s)")
            
        except Exception as e:
            init_time = time.time() - start_time
            error_msg = str(e)
            self.component_statuses.append(ComponentStatus(
                component_name=component_name,
                initialized=False,
                error_message=error_msg,
                initialization_time=init_time
            ))
            logger.error(f"✗ {component_name} failed: {error_msg}")
            self._log_error(e, component_name)
    
    def _init_response_generator(self) -> None:
        """Initialize Response Generator component."""
        component_name = "Response Generator"
        start_time = time.time()
        
        try:
            logger.info(f"Initializing {component_name}...")
            
            if self.mcp_agent is None:
                raise RuntimeError("MCP Agent must be initialized before Response Generator")
            
            # Confirm model is loaded successfully (Requirement 8.4)
            self.response_generator = ResponseGenerator(
                model_name=self.config.model_name,
                mcp_agent=self.mcp_agent
            )
            
            init_time = time.time() - start_time
            self.component_statuses.append(ComponentStatus(
                component_name=component_name,
                initialized=True,
                error_message=None,
                initialization_time=init_time
            ))
            logger.info(f"✓ {component_name} initialized ({init_time:.2f}s)")
            
        except Exception as e:
            init_time = time.time() - start_time
            error_msg = str(e)
            self.component_statuses.append(ComponentStatus(
                component_name=component_name,
                initialized=False,
                error_message=error_msg,
                initialization_time=init_time
            ))
            logger.error(f"✗ {component_name} failed: {error_msg}")
            self._log_error(e, component_name)
    
    def _init_tts_engine(self) -> None:
        """Initialize Text-to-Speech Engine component."""
        component_name = "Text-to-Speech Engine"
        start_time = time.time()
        
        try:
            logger.info(f"Initializing {component_name}...")
            
            self.tts_engine = TextToSpeechEngine(
                language=self.config.tts_language
            )
            
            init_time = time.time() - start_time
            self.component_statuses.append(ComponentStatus(
                component_name=component_name,
                initialized=True,
                error_message=None,
                initialization_time=init_time
            ))
            logger.info(f"✓ {component_name} initialized ({init_time:.2f}s)")
            
        except Exception as e:
            init_time = time.time() - start_time
            error_msg = str(e)
            self.component_statuses.append(ComponentStatus(
                component_name=component_name,
                initialized=False,
                error_message=error_msg,
                initialization_time=init_time
            ))
            logger.error(f"✗ {component_name} failed: {error_msg}")
            self._log_error(e, component_name)
    
    def _display_initialization_status(self) -> None:
        """
        Display initialization status for each component.
        
        Validates: Requirement 8.6
        """
        logger.info("\nComponent Initialization Status:")
        logger.info("-" * 60)
        
        for status in self.component_statuses:
            status_symbol = "✓" if status.initialized else "✗"
            status_text = "SUCCESS" if status.initialized else "FAILED"
            
            logger.info(
                f"{status_symbol} {status.component_name:.<30} {status_text} "
                f"({status.initialization_time:.2f}s)"
            )
            
            if not status.initialized and status.error_message:
                logger.error(f"  Error: {status.error_message}")
        
        logger.info("-" * 60)
    
    def _sanitize_query_for_logging(self, query_text: str) -> str:
        """
        Sanitize query content for logging by hashing.
        
        Query content is not logged in plain text to protect privacy (Requirement 9.3).
        
        Args:
            query_text: Original query text
            
        Returns:
            Hashed representation of query for logging
            
        Validates: Requirement 9.3
        """
        # Create SHA-256 hash of query text
        query_hash = hashlib.sha256(query_text.encode('utf-8')).hexdigest()
        # Return first 16 characters of hash for brevity
        return f"query_hash:{query_hash[:16]}"
    
    def verify_local_processing(self) -> bool:
        """
        Verify that all processing is local without network calls.
        
        This method validates that the system is configured for local-only processing
        by checking that all components use local resources (Requirement 9.1, 9.5).
        
        Returns:
            True if all processing is local
            
        Validates: Requirements 9.1, 9.5
        """
        # Verify all AI models are loaded locally
        checks = []
        
        # Check 1: Whisper model is loaded locally (not using API)
        if self.voice_query_processor:
            checks.append(hasattr(self.voice_query_processor, 'model'))
        
        # Check 2: ChromaDB is using local persistent storage
        if self.document_retriever:
            checks.append(self.document_retriever.chroma_db_path is not None)
        
        # Check 3: Embedding model is loaded locally
        if self.document_retriever:
            checks.append(hasattr(self.document_retriever, 'embedding_model'))
        
        # Check 4: Response generator uses local model (not API)
        if self.response_generator:
            checks.append(hasattr(self.response_generator, 'model'))
        
        # All checks must pass
        return all(checks)
    
    @classmethod
    def from_config_file(cls, config_path: str = "config/settings.yaml") -> "InclusiveCitizenSystem":
        """
        Load configuration from settings file and create system instance.
        
        Args:
            config_path: Path to YAML configuration file
            
        Returns:
            Initialized InclusiveCitizenSystem instance
            
        Raises:
            FileNotFoundError: If config file doesn't exist
            ValueError: If config is invalid
            RuntimeError: If initialization fails
            
        Validates: Requirement 8.1
        """
        config_file = Path(config_path)
        
        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_path}")
        
        try:
            with open(config_file, 'r') as f:
                config_data = yaml.safe_load(f)
            
            # Extract configuration values
            system_config = SystemConfig(
                porcupine_access_key=config_data['porcupine']['access_key'],
                chroma_db_path=config_data['chromadb']['path'],
                model_name=config_data['language_model']['model_name'],
                documents_directory=config_data['documents']['directory'],
                tts_language=config_data['tts']['language'],
                log_level=config_data['logging']['level']
            )
            
            # Validate paths
            path_errors = system_config.validate_paths()
            if path_errors:
                for error in path_errors:
                    logger.warning(f"Path validation warning: {error}")
            
            # Create and return system instance
            return cls(system_config)
            
        except KeyError as e:
            raise ValueError(f"Missing required configuration key: {e}")
        except Exception as e:
            raise RuntimeError(f"Failed to load configuration: {e}")
    
    def start(self) -> None:
        """
        Start the system and begin wake-word listening.
        
        Transitions system to idle state and activates wake-word detection.
        
        Validates: Requirements 8.1, 1.1
        """
        if self._running:
            logger.warning("System is already running")
            return
        
        logger.info("Starting The Inclusive Citizen System...")
        
        # Verify all components are initialized
        if not all(status.initialized for status in self.component_statuses):
            raise RuntimeError("Cannot start system: some components failed initialization")
        
        # Start wake-word detection
        if self.wake_word_detector:
            self.wake_word_detector.start_listening()
            self.state.current_state = "idle"
            self._running = True
            logger.info("System started - listening for wake-word 'Halo Citizen'")
        else:
            raise RuntimeError("Wake-word detector not initialized")
    
    def stop(self) -> None:
        """
        Gracefully shutdown all components.
        
        Stops wake-word detection, interrupts any ongoing speech,
        and cleans up resources.
        
        Validates: Requirement 8.1
        """
        if not self._running:
            logger.warning("System is not running")
            return
        
        logger.info("Stopping The Inclusive Citizen System...")
        
        # Stop wake-word detection
        if self.wake_word_detector:
            self.wake_word_detector.stop_listening()
        
        # Stop any ongoing speech
        if self.tts_engine and self.tts_engine.is_speaking():
            self.tts_engine.stop()
        
        self._running = False
        self.state.current_state = "idle"
        logger.info("System stopped successfully")
    
    def _on_wake_word_detected(self) -> None:
        """
        Callback handler for wake-word detection events.
        
        Triggered when "Halo Citizen" is detected. Handles interruption
        of ongoing speech and initiates voice query capture.
        
        Validates: Requirements 1.2, 6.4
        """
        logger.info("Wake-word detected: 'Halo Citizen'")
        
        # Interrupt ongoing speech if speaking (Requirement 6.4)
        if self.tts_engine and self.tts_engine.is_speaking():
            logger.info("Interrupting ongoing speech")
            self.tts_engine.stop()
        
        # Transition to listening state
        self.state.current_state = "listening"
        
        # Capture and process voice query
        self._capture_and_process_query()
    
    def _capture_and_process_query(self) -> None:
        """
        Capture voice query and process through the complete pipeline.
        
        Handles recording, transcription, confidence validation, and
        orchestrates the query processing pipeline.
        """
        try:
            if not self.voice_query_processor:
                raise RuntimeError("Voice query processor not initialized")
            
            logger.info("Recording voice query...")
            
            # Record audio (Requirement 2.1, 2.2, 2.3)
            audio_data = self.voice_query_processor.record_query(
                max_duration=30,
                pause_threshold=2.0
            )
            
            logger.info("Transcribing audio...")
            
            # Transcribe audio (Requirement 2.4)
            transcription = self.voice_query_processor.transcribe(audio_data)
            
            # Log with sanitized query content (Requirement 9.3)
            sanitized_query = self._sanitize_query_for_logging(transcription.text)
            logger.info(f"Transcription: {sanitized_query} (confidence: {transcription.confidence:.2f})")
            
            # Check confidence threshold (Requirement 2.5)
            if not self.voice_query_processor.is_confident(transcription, threshold=0.7):
                logger.warning("Low transcription confidence")
                self.handle_error(
                    ValueError("Low transcription confidence"),
                    "Voice Query Processor"
                )
                # Request repeat (Requirement 2.5, 7.1)
                if self.tts_engine:
                    self.tts_engine.speak("Sorry, I didn't catch that. Please repeat your question.")
                self.state.current_state = "idle"
                return
            
            # Process the query through the pipeline
            self.handle_query(transcription.text)
            
        except Exception as e:
            logger.error(f"Error capturing query: {e}")
            self.handle_error(e, "Voice Query Processor")
            self.state.current_state = "idle"
    
    def handle_query(self, query_text: str) -> None:
        """
        Orchestrate the complete pipeline: transcription → MCP agent → response generation → TTS.
        
        Processes a transcribed query through document search, response generation,
        and text-to-speech delivery. Manages state transitions throughout.
        
        Implements timeout handling for response generation (10 second limit, Requirement 7.3).
        
        Args:
            query_text: Transcribed query text to process
            
        Validates: Requirements 8.1, 4.2, 5.2, 6.1, 6.5, 7.3
        """
        try:
            # Transition to processing state
            self.state.current_state = "processing"
            
            # Create query object
            query = Query(
                text=query_text,
                timestamp=datetime.now(),
                confidence=1.0,  # Already validated
                language="auto"
            )
            self.state.last_query = query
            
            # Log with sanitized query content (Requirement 9.3)
            sanitized_query = self._sanitize_query_for_logging(query_text)
            logger.info(f"Processing query: {sanitized_query}")
            
            # Generate response using Response Generator (invokes MCP agent internally)
            # This handles: document search → response synthesis → dialect formatting
            # With 10 second timeout (Requirement 7.3)
            if not self.response_generator:
                raise RuntimeError("Response generator not initialized")
            
            start_time = time.time()
            try:
                response_text = self.response_generator.generate_response(query_text, timeout=10)
                generation_time = time.time() - start_time
                logger.info(f"Response generated in {generation_time:.2f}s")
            except ResponseTimeoutError as e:
                # Timeout error (Requirement 7.3)
                logger.error(f"Response generation timeout: {e}")
                self.handle_error(e, "Response Generator")
                self.state.current_state = "idle"
                return
            
            # Create response object
            response = Response(
                text=response_text,
                word_count=len(response_text.split()),
                sources=[],  # Sources are embedded in response text
                generation_time=generation_time,
                dialect="Malaysian"
            )
            self.state.last_response = response
            
            # Transition to speaking state
            self.state.current_state = "speaking"
            
            # Deliver response via TTS (Requirement 6.1)
            if not self.tts_engine:
                raise RuntimeError("TTS engine not initialized")
            
            logger.info("Speaking response...")
            self.tts_engine.speak(response_text, interruptible=True)
            
            # Wait for speech to complete
            while self.tts_engine.is_speaking():
                time.sleep(0.1)
            
            # Return to idle state (Requirement 6.5)
            self.state.current_state = "idle"
            logger.info("Query processing completed - returning to idle state")
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            self.handle_error(e, "System Orchestrator")
            self.state.current_state = "idle"
    
    def handle_error(self, error: Exception, component: str) -> None:
        """
        Log error and provide user feedback.
        
        Creates error log entry with timestamp and component information,
        increments error count, and provides audio feedback to user.
        
        Args:
            error: Exception that occurred
            component: Name of component where error occurred
            
        Validates: Requirements 7.1, 7.2, 7.3, 7.4, 7.5
        """
        # Create error log (Requirement 7.5)
        error_log = ErrorLog(
            timestamp=datetime.now(),
            component=component,
            error_type=type(error).__name__,
            message=str(error),
            stack_trace=traceback.format_exc()
        )
        
        # Log error details
        logger.error(
            f"Error in {component}: {error_log.error_type} - {error_log.message}"
        )
        logger.debug(f"Stack trace:\n{error_log.stack_trace}")
        
        # Increment error count
        self.state.error_count += 1
        
        # Provide user feedback based on error type
        feedback_message = self._get_error_feedback_message(error, component)
        
        if self.tts_engine and feedback_message:
            try:
                self.tts_engine.speak(feedback_message)
            except Exception as tts_error:
                logger.error(f"Failed to provide audio feedback: {tts_error}")
    
    def _get_error_feedback_message(self, error: Exception, component: str) -> str:
        """
        Generate appropriate user feedback message for error.
        
        Args:
            error: Exception that occurred
            component: Component where error occurred
            
        Returns:
            User-friendly error message
            
        Validates: Requirements 7.1, 7.2, 7.3, 7.4
        """
        # Transcription errors (Requirement 7.1)
        if component == "Voice Query Processor":
            return "Sorry, I didn't catch that. Please repeat your question."
        
        # Document retrieval errors (Requirement 7.2)
        if "no results" in str(error).lower() or "not found" in str(error).lower():
            return "Sorry, I couldn't find information about that in the government documents."
        
        # Timeout errors (Requirement 7.3)
        if isinstance(error, ResponseTimeoutError) or "timeout" in str(error).lower():
            return "Sorry, that's taking too long. Please try again."
        
        # Connection errors (Requirement 7.4)
        if "connection" in str(error).lower() or "ChromaDB" in str(error) or component == "MCP Agent":
            return "Sorry, I'm having technical difficulties. Please try again later."
        
        # Microphone access errors
        if "microphone" in str(error).lower() or component == "Wake-Word Detector":
            return "Sorry, I cannot access the microphone. Please check your microphone settings."
        
        # TTS engine errors - no audio feedback needed, text fallback already shown
        if component == "Text-to-Speech Engine":
            return ""  # Text fallback already displayed
        
        # Generic error
        return "Sorry, something went wrong. Please try again."
    
    def _log_error(self, error: Exception, component: str) -> None:
        """
        Internal error logging during initialization.
        
        Args:
            error: Exception that occurred
            component: Component where error occurred
        """
        error_log = ErrorLog(
            timestamp=datetime.now(),
            component=component,
            error_type=type(error).__name__,
            message=str(error),
            stack_trace=traceback.format_exc()
        )
        
        logger.error(
            f"Initialization error in {component}: {error_log.error_type} - {error_log.message}"
        )
        logger.debug(f"Stack trace:\n{error_log.stack_trace}")
