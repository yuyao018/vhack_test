"""
Example usage of The Inclusive Citizen data models.

This script demonstrates how to create and use the various data models
defined in src/models.py.
"""

import sys
from pathlib import Path

# Add parent directory to path to import src module
sys.path.insert(0, str(Path(__file__).parent.parent))

from datetime import datetime
from src.models import (
    AudioFrame,
    TranscriptionResult,
    DocumentChunk,
    Query,
    Response,
    SystemState,
    SystemConfig,
    ComponentStatus,
    ErrorLog,
    PDFDocument,
    TextChunk,
    Embedding,
    SearchResult,
    ToolResult
)


def example_audio_processing():
    """Example: Audio processing workflow."""
    print("=== Audio Processing Example ===")
    
    # Create an audio frame
    audio_frame = AudioFrame(
        data=b"sample_audio_bytes",
        sample_rate=16000,
        channels=1,
        timestamp=1234567890.5
    )
    print(f"Audio frame: {audio_frame.sample_rate}Hz, {audio_frame.channels} channel(s)")
    
    # Create a transcription result
    transcription = TranscriptionResult(
        text="Apa polisi untuk bantuan kewangan?",
        confidence=0.92,
        language="ms-MY"
    )
    print(f"Transcription: '{transcription.text}' (confidence: {transcription.confidence})")
    print()


def example_document_retrieval():
    """Example: Document retrieval workflow."""
    print("=== Document Retrieval Example ===")
    
    # Create a PDF document metadata
    pdf_doc = PDFDocument(
        path="./data/documents/bantuan_kewangan.pdf",
        filename="bantuan_kewangan.pdf",
        total_pages=15,
        last_modified=datetime.now()
    )
    print(f"PDF: {pdf_doc.filename} ({pdf_doc.total_pages} pages)")
    
    # Create text chunks
    text_chunk = TextChunk(
        text="Bantuan kewangan tersedia untuk keluarga berpendapatan rendah...",
        token_count=512,
        source_document="bantuan_kewangan.pdf",
        page_number=3,
        chunk_index=5
    )
    print(f"Text chunk: {text_chunk.token_count} tokens from page {text_chunk.page_number}")
    
    # Create an embedding
    embedding = Embedding(
        vector=[0.1, 0.2, 0.3, 0.4, 0.5],  # Simplified for example
        chunk_id="chunk_bantuan_003_005",
        metadata={
            "source": "bantuan_kewangan.pdf",
            "page": 3,
            "chunk_index": 5
        }
    )
    print(f"Embedding: {len(embedding.vector)} dimensions")
    
    # Create document chunks from search results
    doc_chunk = DocumentChunk(
        text="Bantuan kewangan tersedia untuk keluarga berpendapatan rendah...",
        source="bantuan_kewangan.pdf",
        page_number=3,
        chunk_index=5,
        similarity_score=0.87
    )
    print(f"Document chunk: similarity score {doc_chunk.similarity_score}")
    
    # Create search result
    search_result = SearchResult(
        chunks=[doc_chunk],
        query="bantuan kewangan",
        total_results=1,
        search_duration=0.45
    )
    print(f"Search result: {search_result.total_results} result(s) in {search_result.search_duration}s")
    print()


def example_query_response_flow():
    """Example: Query and response workflow."""
    print("=== Query and Response Flow Example ===")
    
    # Create a query
    query = Query(
        text="Macam mana nak apply bantuan kewangan?",
        timestamp=datetime.now(),
        confidence=0.89,
        language="ms-MY"
    )
    print(f"Query: '{query.text}'")
    print(f"Confidence: {query.confidence}, Language: {query.language}")
    
    # Create a response
    response = Response(
        text="Untuk apply bantuan kewangan, you kena pergi ke pejabat daerah dengan IC dan slip gaji. Senang je!",
        word_count=18,
        sources=["bantuan_kewangan.pdf"],
        generation_time=3.2,
        dialect="Manglish"
    )
    print(f"Response: '{response.text}'")
    print(f"Word count: {response.word_count}, Generation time: {response.generation_time}s")
    print(f"Sources: {', '.join(response.sources)}")
    print()


def example_system_state():
    """Example: System state management."""
    print("=== System State Example ===")
    
    # Create initial system state
    state = SystemState(
        current_state="idle",
        last_query=None,
        last_response=None,
        error_count=0
    )
    print(f"Initial state: {state.current_state}")
    
    # Update state with query
    query = Query(
        text="Test query",
        timestamp=datetime.now(),
        confidence=0.9,
        language="en"
    )
    state.current_state = "processing"
    state.last_query = query
    print(f"Updated state: {state.current_state}")
    
    # Update state with response
    response = Response(
        text="Test response",
        word_count=2,
        sources=["test.pdf"],
        generation_time=1.0,
        dialect="English"
    )
    state.current_state = "speaking"
    state.last_response = response
    print(f"Final state: {state.current_state}")
    print()


def example_configuration():
    """Example: System configuration."""
    print("=== System Configuration Example ===")
    
    config = SystemConfig(
        porcupine_access_key="your_porcupine_key_here",
        chroma_db_path="./data/chroma_db",
        model_name="aisingapore/Gemma-SEA-LION-v4-4B-VL",
        documents_directory="./data/documents",
        tts_language="ms-MY",
        log_level="INFO"
    )
    print(f"Model: {config.model_name}")
    print(f"TTS Language: {config.tts_language}")
    print(f"Log Level: {config.log_level}")
    
    # Validate paths (will show errors if paths don't exist)
    errors = config.validate_paths()
    if errors:
        print("Path validation errors:")
        for error in errors:
            print(f"  - {error}")
    else:
        print("All paths validated successfully")
    print()


def example_component_status():
    """Example: Component initialization status."""
    print("=== Component Status Example ===")
    
    statuses = [
        ComponentStatus(
            component_name="WakeWordDetector",
            initialized=True,
            error_message=None,
            initialization_time=0.5
        ),
        ComponentStatus(
            component_name="VoiceQueryProcessor",
            initialized=True,
            error_message=None,
            initialization_time=2.3
        ),
        ComponentStatus(
            component_name="DocumentRetriever",
            initialized=False,
            error_message="Failed to connect to ChromaDB",
            initialization_time=0.1
        )
    ]
    
    for status in statuses:
        status_str = "✓" if status.initialized else "✗"
        print(f"{status_str} {status.component_name}: {status.initialization_time}s")
        if status.error_message:
            print(f"  Error: {status.error_message}")
    print()


def example_error_logging():
    """Example: Error logging."""
    print("=== Error Logging Example ===")
    
    error = ErrorLog(
        timestamp=datetime.now(),
        component="DocumentRetriever",
        error_type="ConnectionError",
        message="Failed to connect to ChromaDB at ./data/chroma_db",
        stack_trace="Traceback (most recent call last):\n  File..."
    )
    
    print(f"Error in {error.component}:")
    print(f"  Type: {error.error_type}")
    print(f"  Message: {error.message}")
    print(f"  Timestamp: {error.timestamp}")
    
    # Convert to dictionary for JSON serialization
    error_dict = error.to_dict()
    print(f"  Serialized: {list(error_dict.keys())}")
    print()


def example_tool_result():
    """Example: MCP tool result."""
    print("=== Tool Result Example ===")
    
    # Successful tool call
    success_result = ToolResult(
        success=True,
        content="Found 3 relevant document chunks",
        error=None
    )
    print(f"Success: {success_result.success}")
    print(f"Content: {success_result.content}")
    
    # Failed tool call
    error_result = ToolResult(
        success=False,
        content="",
        error="ChromaDB connection timeout"
    )
    print(f"Success: {error_result.success}")
    print(f"Error: {error_result.error}")
    print()


if __name__ == "__main__":
    print("The Inclusive Citizen - Data Models Usage Examples\n")
    print("=" * 60)
    print()
    
    example_audio_processing()
    example_document_retrieval()
    example_query_response_flow()
    example_system_state()
    example_configuration()
    example_component_status()
    example_error_logging()
    example_tool_result()
    
    print("=" * 60)
    print("\n✅ All examples completed successfully!")
