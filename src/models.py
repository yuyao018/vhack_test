"""
Data models and type definitions for The Inclusive Citizen system.

This module contains all dataclass definitions used across components to ensure
type safety and consistent data structures throughout the voice-activated
accessibility pipeline.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Optional, Dict, Any
from pathlib import Path


# Audio Processing Models

@dataclass
class AudioFrame:
    """Represents a single frame of audio data."""
    data: bytes
    sample_rate: int
    channels: int
    timestamp: float
    
    def __post_init__(self):
        """Validate audio frame parameters."""
        if not self.data:
            raise ValueError("Audio data cannot be empty")
        if self.sample_rate <= 0:
            raise ValueError(f"Sample rate must be positive, got {self.sample_rate}")
        if self.channels not in (1, 2):
            raise ValueError(f"Channels must be 1 (mono) or 2 (stereo), got {self.channels}")
        if self.timestamp < 0:
            raise ValueError(f"Timestamp cannot be negative, got {self.timestamp}")


@dataclass
class TranscriptionResult:
    """Result of speech-to-text transcription."""
    text: str
    confidence: float
    language: str
    
    def __post_init__(self):
        """Validate transcription result."""
        if not isinstance(self.text, str):
            raise TypeError(f"Text must be a string, got {type(self.text)}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be between 0 and 1, got {self.confidence}")
        if not self.language:
            raise ValueError("Language cannot be empty")


# Document Processing Models

@dataclass
class PDFDocument:
    """Metadata for a PDF document."""
    path: str
    filename: str
    total_pages: int
    last_modified: datetime
    
    def __post_init__(self):
        """Validate PDF document metadata."""
        if not self.path:
            raise ValueError("Path cannot be empty")
        if not self.filename:
            raise ValueError("Filename cannot be empty")
        if self.total_pages <= 0:
            raise ValueError(f"Total pages must be positive, got {self.total_pages}")
        if not isinstance(self.last_modified, datetime):
            raise TypeError(f"last_modified must be datetime, got {type(self.last_modified)}")


@dataclass
class TextChunk:
    """A chunk of text extracted from a document."""
    text: str
    token_count: int
    source_document: str
    page_number: int
    chunk_index: int
    
    def __post_init__(self):
        """Validate text chunk."""
        if not self.text:
            raise ValueError("Text cannot be empty")
        if self.token_count <= 0:
            raise ValueError(f"Token count must be positive, got {self.token_count}")
        if not self.source_document:
            raise ValueError("Source document cannot be empty")
        if self.page_number < 0:
            raise ValueError(f"Page number cannot be negative, got {self.page_number}")
        if self.chunk_index < 0:
            raise ValueError(f"Chunk index cannot be negative, got {self.chunk_index}")


@dataclass
class Embedding:
    """Vector embedding for a text chunk."""
    vector: List[float]
    chunk_id: str
    metadata: Dict[str, Any]
    
    def __post_init__(self):
        """Validate embedding."""
        if not self.vector:
            raise ValueError("Vector cannot be empty")
        if not all(isinstance(v, (int, float)) for v in self.vector):
            raise TypeError("All vector elements must be numeric")
        if not self.chunk_id:
            raise ValueError("Chunk ID cannot be empty")
        if not isinstance(self.metadata, dict):
            raise TypeError(f"Metadata must be a dict, got {type(self.metadata)}")


@dataclass
class DocumentChunk:
    """A document chunk with similarity score from search results."""
    text: str
    source: str
    page_number: int
    chunk_index: int
    similarity_score: float
    
    def __post_init__(self):
        """Validate document chunk."""
        if not self.text:
            raise ValueError("Text cannot be empty")
        if not self.source:
            raise ValueError("Source cannot be empty")
        if self.page_number < 0:
            raise ValueError(f"Page number cannot be negative, got {self.page_number}")
        if self.chunk_index < 0:
            raise ValueError(f"Chunk index cannot be negative, got {self.chunk_index}")
        if not 0.0 <= self.similarity_score <= 1.0:
            raise ValueError(f"Similarity score must be between 0 and 1, got {self.similarity_score}")


# Query Processing Models

@dataclass
class Query:
    """A user query with metadata."""
    text: str
    timestamp: datetime
    confidence: float
    language: str
    
    def __post_init__(self):
        """Validate query."""
        if not isinstance(self.text, str):
            raise TypeError(f"Text must be a string, got {type(self.text)}")
        if not isinstance(self.timestamp, datetime):
            raise TypeError(f"Timestamp must be datetime, got {type(self.timestamp)}")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"Confidence must be between 0 and 1, got {self.confidence}")
        if not self.language:
            raise ValueError("Language cannot be empty")


@dataclass
class SearchResult:
    """Results from a document search operation."""
    chunks: List[DocumentChunk]
    query: str
    total_results: int
    search_duration: float
    
    def __post_init__(self):
        """Validate search result."""
        if not isinstance(self.chunks, list):
            raise TypeError(f"Chunks must be a list, got {type(self.chunks)}")
        if not all(isinstance(chunk, DocumentChunk) for chunk in self.chunks):
            raise TypeError("All chunks must be DocumentChunk instances")
        if not isinstance(self.query, str):
            raise TypeError(f"Query must be a string, got {type(self.query)}")
        if self.total_results < 0:
            raise ValueError(f"Total results cannot be negative, got {self.total_results}")
        if self.search_duration < 0:
            raise ValueError(f"Search duration cannot be negative, got {self.search_duration}")


# Response Generation Models

@dataclass
class Response:
    """A generated response with metadata."""
    text: str
    word_count: int
    sources: List[str]
    generation_time: float
    dialect: str
    
    def __post_init__(self):
        """Validate response."""
        if not isinstance(self.text, str):
            raise TypeError(f"Text must be a string, got {type(self.text)}")
        if self.word_count < 0:
            raise ValueError(f"Word count cannot be negative, got {self.word_count}")
        if not isinstance(self.sources, list):
            raise TypeError(f"Sources must be a list, got {type(self.sources)}")
        if not all(isinstance(s, str) for s in self.sources):
            raise TypeError("All sources must be strings")
        if self.generation_time < 0:
            raise ValueError(f"Generation time cannot be negative, got {self.generation_time}")
        if not self.dialect:
            raise ValueError("Dialect cannot be empty")


@dataclass
class ToolResult:
    """Result from an MCP tool invocation."""
    success: bool
    content: str
    error: Optional[str] = None
    
    def __post_init__(self):
        """Validate tool result."""
        if not isinstance(self.success, bool):
            raise TypeError(f"Success must be a bool, got {type(self.success)}")
        if not isinstance(self.content, str):
            raise TypeError(f"Content must be a string, got {type(self.content)}")
        if self.error is not None and not isinstance(self.error, str):
            raise TypeError(f"Error must be a string or None, got {type(self.error)}")


# System State and Configuration Models

@dataclass
class SystemState:
    """Current state of the system."""
    current_state: str  # "idle", "listening", "processing", "speaking"
    last_query: Optional[Query] = None
    last_response: Optional[Response] = None
    error_count: int = 0
    
    def __post_init__(self):
        """Validate system state."""
        valid_states = {"idle", "listening", "processing", "speaking"}
        if self.current_state not in valid_states:
            raise ValueError(f"Invalid state '{self.current_state}', must be one of {valid_states}")
        if self.last_query is not None and not isinstance(self.last_query, Query):
            raise TypeError(f"last_query must be Query or None, got {type(self.last_query)}")
        if self.last_response is not None and not isinstance(self.last_response, Response):
            raise TypeError(f"last_response must be Response or None, got {type(self.last_response)}")
        if self.error_count < 0:
            raise ValueError(f"Error count cannot be negative, got {self.error_count}")


@dataclass
class SystemConfig:
    """System configuration parameters."""
    porcupine_access_key: str
    chroma_db_path: str
    model_name: str
    documents_directory: str
    tts_language: str
    log_level: str
    
    def __post_init__(self):
        """Validate system configuration."""
        if not self.porcupine_access_key:
            raise ValueError("Porcupine access key cannot be empty")
        if not self.chroma_db_path:
            raise ValueError("ChromaDB path cannot be empty")
        if not self.model_name:
            raise ValueError("Model name cannot be empty")
        if not self.documents_directory:
            raise ValueError("Documents directory cannot be empty")
        if not self.tts_language:
            raise ValueError("TTS language cannot be empty")
        
        valid_log_levels = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if self.log_level.upper() not in valid_log_levels:
            raise ValueError(f"Invalid log level '{self.log_level}', must be one of {valid_log_levels}")
    
    def validate_paths(self) -> List[str]:
        """
        Validate that required paths exist and are accessible.
        
        Returns:
            List of validation error messages (empty if all valid).
        """
        errors = []
        
        # Check ChromaDB path parent directory exists
        chroma_path = Path(self.chroma_db_path)
        if not chroma_path.parent.exists():
            errors.append(f"ChromaDB parent directory does not exist: {chroma_path.parent}")
        
        # Check documents directory exists
        docs_path = Path(self.documents_directory)
        if not docs_path.exists():
            errors.append(f"Documents directory does not exist: {docs_path}")
        elif not docs_path.is_dir():
            errors.append(f"Documents path is not a directory: {docs_path}")
        
        return errors


@dataclass
class ComponentStatus:
    """Status of a system component during initialization."""
    component_name: str
    initialized: bool
    error_message: Optional[str]
    initialization_time: float
    
    def __post_init__(self):
        """Validate component status."""
        if not self.component_name:
            raise ValueError("Component name cannot be empty")
        if not isinstance(self.initialized, bool):
            raise TypeError(f"Initialized must be a bool, got {type(self.initialized)}")
        if self.error_message is not None and not isinstance(self.error_message, str):
            raise TypeError(f"Error message must be a string or None, got {type(self.error_message)}")
        if self.initialization_time < 0:
            raise ValueError(f"Initialization time cannot be negative, got {self.initialization_time}")


@dataclass
class ErrorLog:
    """Log entry for system errors."""
    timestamp: datetime
    component: str
    error_type: str
    message: str
    stack_trace: Optional[str] = None
    
    def __post_init__(self):
        """Validate error log."""
        if not isinstance(self.timestamp, datetime):
            raise TypeError(f"Timestamp must be datetime, got {type(self.timestamp)}")
        if not self.component:
            raise ValueError("Component cannot be empty")
        if not self.error_type:
            raise ValueError("Error type cannot be empty")
        if not self.message:
            raise ValueError("Message cannot be empty")
        if self.stack_trace is not None and not isinstance(self.stack_trace, str):
            raise TypeError(f"Stack trace must be a string or None, got {type(self.stack_trace)}")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert error log to dictionary format for JSON serialization."""
        return {
            "timestamp": self.timestamp.isoformat(),
            "component": self.component,
            "error_type": self.error_type,
            "message": self.message,
            "stack_trace": self.stack_trace
        }
