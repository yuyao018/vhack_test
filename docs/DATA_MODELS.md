# Data Models Documentation

This document describes all data models used in The Inclusive Citizen system. These models ensure type safety and consistent data structures throughout the voice-activated accessibility pipeline.

## Overview

All data models are implemented as Python dataclasses with:
- Type hints for all fields
- Validation logic in `__post_init__` methods
- Clear error messages for invalid data
- Optional helper methods for serialization and utility functions

## Audio Processing Models

### AudioFrame

Represents a single frame of audio data captured from the microphone.

**Fields:**
- `data: bytes` - Raw audio data
- `sample_rate: int` - Sample rate in Hz (e.g., 16000)
- `channels: int` - Number of audio channels (1 for mono, 2 for stereo)
- `timestamp: float` - Unix timestamp when the frame was captured

**Validation:**
- Audio data cannot be empty
- Sample rate must be positive
- Channels must be 1 or 2
- Timestamp cannot be negative

**Example:**
```python
frame = AudioFrame(
    data=b"audio_bytes",
    sample_rate=16000,
    channels=1,
    timestamp=1234567890.5
)
```

### TranscriptionResult

Result of speech-to-text transcription from the Voice Query Processor.

**Fields:**
- `text: str` - Transcribed text
- `confidence: float` - Confidence score (0.0 to 1.0)
- `language: str` - Detected language code (e.g., "ms-MY", "en")

**Validation:**
- Text must be a string
- Confidence must be between 0.0 and 1.0
- Language cannot be empty

**Example:**
```python
result = TranscriptionResult(
    text="Apa polisi untuk bantuan kewangan?",
    confidence=0.92,
    language="ms-MY"
)
```

## Document Processing Models

### PDFDocument

Metadata for a government PDF document.

**Fields:**
- `path: str` - Full file path to the PDF
- `filename: str` - Name of the PDF file
- `total_pages: int` - Number of pages in the document
- `last_modified: datetime` - Last modification timestamp

**Validation:**
- Path and filename cannot be empty
- Total pages must be positive
- last_modified must be a datetime object

**Example:**
```python
doc = PDFDocument(
    path="./data/documents/policy.pdf",
    filename="policy.pdf",
    total_pages=15,
    last_modified=datetime.now()
)
```

### TextChunk

A chunk of text extracted from a document during indexing.

**Fields:**
- `text: str` - The text content
- `token_count: int` - Number of tokens in the chunk
- `source_document: str` - Name of the source PDF
- `page_number: int` - Page number in the source document
- `chunk_index: int` - Index of this chunk in the document

**Validation:**
- Text cannot be empty
- Token count must be positive
- Source document cannot be empty
- Page number and chunk index cannot be negative

**Example:**
```python
chunk = TextChunk(
    text="Bantuan kewangan tersedia...",
    token_count=512,
    source_document="policy.pdf",
    page_number=3,
    chunk_index=5
)
```

### Embedding

Vector embedding for a text chunk stored in ChromaDB.

**Fields:**
- `vector: List[float]` - The embedding vector
- `chunk_id: str` - Unique identifier for the chunk
- `metadata: Dict[str, Any]` - Additional metadata

**Validation:**
- Vector cannot be empty
- All vector elements must be numeric
- Chunk ID cannot be empty
- Metadata must be a dictionary

**Example:**
```python
embedding = Embedding(
    vector=[0.1, 0.2, 0.3, ...],
    chunk_id="chunk_policy_003_005",
    metadata={"source": "policy.pdf", "page": 3}
)
```

### DocumentChunk

A document chunk with similarity score from search results.

**Fields:**
- `text: str` - The chunk text
- `source: str` - Source document name
- `page_number: int` - Page number in source
- `chunk_index: int` - Chunk index in document
- `similarity_score: float` - Similarity score (0.0 to 1.0)

**Validation:**
- Text and source cannot be empty
- Page number and chunk index cannot be negative
- Similarity score must be between 0.0 and 1.0

**Example:**
```python
chunk = DocumentChunk(
    text="Bantuan kewangan tersedia...",
    source="policy.pdf",
    page_number=3,
    chunk_index=5,
    similarity_score=0.87
)
```

## Query Processing Models

### Query

A user query with metadata.

**Fields:**
- `text: str` - The query text
- `timestamp: datetime` - When the query was made
- `confidence: float` - Transcription confidence (0.0 to 1.0)
- `language: str` - Query language code

**Validation:**
- Text must be a string
- Timestamp must be a datetime object
- Confidence must be between 0.0 and 1.0
- Language cannot be empty

**Example:**
```python
query = Query(
    text="Macam mana nak apply bantuan?",
    timestamp=datetime.now(),
    confidence=0.89,
    language="ms-MY"
)
```

### SearchResult

Results from a document search operation.

**Fields:**
- `chunks: List[DocumentChunk]` - Retrieved document chunks
- `query: str` - The search query
- `total_results: int` - Total number of results
- `search_duration: float` - Time taken for search in seconds

**Validation:**
- Chunks must be a list of DocumentChunk instances
- Query must be a string
- Total results cannot be negative
- Search duration cannot be negative

**Example:**
```python
result = SearchResult(
    chunks=[chunk1, chunk2],
    query="bantuan kewangan",
    total_results=2,
    search_duration=0.45
)
```

## Response Generation Models

### Response

A generated response with metadata.

**Fields:**
- `text: str` - The response text
- `word_count: int` - Number of words in response
- `sources: List[str]` - Source document names
- `generation_time: float` - Time taken to generate in seconds
- `dialect: str` - Dialect used (e.g., "Manglish", "Bahasa Malaysia")

**Validation:**
- Text must be a string
- Word count cannot be negative
- Sources must be a list of strings
- Generation time cannot be negative
- Dialect cannot be empty

**Example:**
```python
response = Response(
    text="Untuk apply bantuan, you kena pergi ke pejabat daerah...",
    word_count=18,
    sources=["policy.pdf"],
    generation_time=3.2,
    dialect="Manglish"
)
```

### ToolResult

Result from an MCP tool invocation.

**Fields:**
- `success: bool` - Whether the tool call succeeded
- `content: str` - Result content or message
- `error: Optional[str]` - Error message if failed

**Validation:**
- Success must be a boolean
- Content must be a string
- Error must be a string or None

**Example:**
```python
result = ToolResult(
    success=True,
    content="Found 3 relevant chunks",
    error=None
)
```

## System State and Configuration Models

### SystemState

Current state of the system.

**Fields:**
- `current_state: str` - One of: "idle", "listening", "processing", "speaking"
- `last_query: Optional[Query]` - Most recent query
- `last_response: Optional[Response]` - Most recent response
- `error_count: int` - Number of errors encountered

**Validation:**
- Current state must be one of the valid states
- last_query must be Query or None
- last_response must be Response or None
- Error count cannot be negative

**Example:**
```python
state = SystemState(
    current_state="idle",
    last_query=None,
    last_response=None,
    error_count=0
)
```

### SystemConfig

System configuration parameters.

**Fields:**
- `porcupine_access_key: str` - Picovoice Porcupine API key
- `chroma_db_path: str` - Path to ChromaDB database
- `model_name: str` - Name of the LLM model
- `documents_directory: str` - Path to government documents
- `tts_language: str` - Text-to-speech language code
- `log_level: str` - Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)

**Validation:**
- All string fields cannot be empty
- Log level must be one of the valid levels

**Methods:**
- `validate_paths() -> List[str]` - Validates that required paths exist and are accessible

**Example:**
```python
config = SystemConfig(
    porcupine_access_key="your_key_here",
    chroma_db_path="./data/chroma_db",
    model_name="aisingapore/Gemma-SEA-LION-v4-4B-VL",
    documents_directory="./data/documents",
    tts_language="ms-MY",
    log_level="INFO"
)

# Validate paths
errors = config.validate_paths()
if errors:
    print("Configuration errors:", errors)
```

### ComponentStatus

Status of a system component during initialization.

**Fields:**
- `component_name: str` - Name of the component
- `initialized: bool` - Whether initialization succeeded
- `error_message: Optional[str]` - Error message if failed
- `initialization_time: float` - Time taken to initialize in seconds

**Validation:**
- Component name cannot be empty
- Initialized must be a boolean
- Error message must be a string or None
- Initialization time cannot be negative

**Example:**
```python
status = ComponentStatus(
    component_name="WakeWordDetector",
    initialized=True,
    error_message=None,
    initialization_time=0.5
)
```

### ErrorLog

Log entry for system errors.

**Fields:**
- `timestamp: datetime` - When the error occurred
- `component: str` - Component where error occurred
- `error_type: str` - Type of error (e.g., "ConnectionError")
- `message: str` - Error message
- `stack_trace: Optional[str]` - Stack trace if available

**Validation:**
- Timestamp must be a datetime object
- Component, error_type, and message cannot be empty
- Stack trace must be a string or None

**Methods:**
- `to_dict() -> Dict[str, Any]` - Converts error log to dictionary for JSON serialization

**Example:**
```python
error = ErrorLog(
    timestamp=datetime.now(),
    component="DocumentRetriever",
    error_type="ConnectionError",
    message="Failed to connect to ChromaDB",
    stack_trace="Traceback..."
)

# Serialize to JSON
error_dict = error.to_dict()
```

## Usage Guidelines

### Type Safety

All models use type hints and validation to ensure data integrity:

```python
# This will raise ValueError
try:
    result = TranscriptionResult(
        text="test",
        confidence=1.5,  # Invalid: must be 0.0-1.0
        language="en"
    )
except ValueError as e:
    print(f"Validation error: {e}")
```

### Immutability

While dataclasses are not immutable by default, treat model instances as immutable after creation. Create new instances for state changes:

```python
# Good: Create new state
new_state = SystemState(
    current_state="processing",
    last_query=query,
    last_response=None,
    error_count=0
)

# Avoid: Mutating existing state (unless necessary)
state.current_state = "processing"  # Works but not recommended
```

### Error Handling

All models raise descriptive errors for invalid data:

```python
try:
    chunk = DocumentChunk(
        text="",  # Invalid: cannot be empty
        source="test.pdf",
        page_number=1,
        chunk_index=0,
        similarity_score=0.8
    )
except ValueError as e:
    print(f"Invalid chunk: {e}")
```

## Integration with Components

The data models are used throughout the system:

- **WakeWordDetector** → produces activation events
- **VoiceQueryProcessor** → produces `TranscriptionResult` and `Query`
- **DocumentRetriever** → works with `PDFDocument`, `TextChunk`, `Embedding`, `DocumentChunk`, `SearchResult`
- **MCPAgent** → produces `ToolResult`
- **ResponseGenerator** → produces `Response`
- **SystemOrchestrator** → manages `SystemState`, `SystemConfig`, `ComponentStatus`, `ErrorLog`

## Testing

All models include validation logic that can be tested:

```python
def test_audio_frame_validation():
    # Valid frame
    frame = AudioFrame(
        data=b"test",
        sample_rate=16000,
        channels=1,
        timestamp=1.0
    )
    assert frame.sample_rate == 16000
    
    # Invalid frame
    with pytest.raises(ValueError):
        AudioFrame(
            data=b"test",
            sample_rate=-1,  # Invalid
            channels=1,
            timestamp=1.0
        )
```

## Future Enhancements

Potential improvements to the data models:

1. **Serialization**: Add `to_json()` and `from_json()` methods for all models
2. **Validation**: Add more sophisticated validation (e.g., file path existence checks)
3. **Immutability**: Use `frozen=True` for dataclasses that should be immutable
4. **Versioning**: Add version fields for backward compatibility
5. **Metrics**: Add performance metrics fields to track system behavior

## References

- Design Document: `.kiro/specs/inclusive-citizen/design.md`
- Requirements: `.kiro/specs/inclusive-citizen/requirements.md`
- Implementation: `src/models.py`
- Examples: `examples/models_usage_example.py`
