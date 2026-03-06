# Design Document: The Inclusive Citizen

## Overview

The Inclusive Citizen is a voice-activated accessibility system that enables Malaysian citizens to access and understand local government information through natural voice interaction. The system architecture follows an agentic AI pattern using the Model Context Protocol (MCP), where a language model can dynamically invoke tools to search government documents as needed.

The system operates entirely locally to ensure privacy, processing voice queries through a pipeline of specialized components:

1. **Wake-word detection** using Picovoice Porcupine listens for "Halo Citizen"
2. **Voice capture and transcription** converts spoken queries to text
3. **MCP-based agentic search** allows the LLM to retrieve relevant document chunks via tool calls
4. **Response generation** using Gemma-SEA-LION-v4-4B-VL produces simplified answers in Malaysian dialects
5. **Text-to-speech delivery** speaks the response aloud

The design prioritizes accessibility, privacy, and responsiveness while handling the unique linguistic requirements of Malaysian users.

## Architecture

### System Components

```mermaid
graph TD
    A[User] -->|"Halo Citizen"| B[Wake-Word Detector]
    B -->|Activates| C[Voice Query Processor]
    A -->|Voice Query| C
    C -->|Transcribed Text| D[MCP Agent]
    D -->|Tool Call: search_documents| E[Document Retriever]
    E -->|Query| F[ChromaDB Vector Store]
    F -->|Top 5 Chunks| E
    E -->|Retrieved Context| D
    D -->|Context + Query| G[Response Generator]
    G -->|Simplified Response| H[Text-to-Speech]
    H -->|Audio| A
    
    I[PDF Documents] -->|Indexing| E
    E -->|Embeddings| F


### Component Interaction Flow

1. **Idle State**: Wake-Word Detector continuously monitors audio input
2. **Activation**: Upon detecting "Halo Citizen", system plays confirmation beep and activates Voice Query Processor
3. **Query Capture**: Voice Query Processor records audio until 2-second pause or 30-second timeout
4. **Transcription**: Audio is transcribed to text with confidence scoring
5. **Agentic Search**: MCP Agent receives query and invokes Response Generator
6. **Tool Invocation**: Response Generator determines it needs information and calls search_documents tool
7. **Retrieval**: Document Retriever performs semantic search in ChromaDB and returns top 5 chunks
8. **Response Synthesis**: Response Generator creates simplified answer in local dialect
9. **Audio Delivery**: Text-to-speech converts response to audio and plays it
10. **Return to Idle**: System returns to wake-word listening state

### Technology Stack

- **Wake-word Detection**: Picovoice Porcupine (requires access key)
- **Voice Transcription**: Whisper or similar speech-to-text model
- **Vector Database**: ChromaDB for document embeddings
- **Embedding Model**: sentence-transformers or similar for semantic search
- **LLM**: aisingapore/Gemma-SEA-LION-v4-4B-VL for response generation
- **MCP Framework**: Python MCP SDK for tool registration and invocation
- **Text-to-Speech**: pyttsx3 or gTTS for audio output
- **PDF Processing**: PyPDF2 or pdfplumber for document ingestion

## Components and Interfaces

### Wake-Word Detector

**Responsibilities**:
- Continuously monitor audio input for wake-word phrase
- Adjust sensitivity based on ambient noise levels
- Trigger Voice Query Processor upon detection
- Provide audio feedback for activation

**Interface**:
```python
class WakeWordDetector:
    def __init__(self, access_key: str, sensitivity: float = 0.5):
        """Initialize Porcupine with access key and sensitivity"""
        
    def start_listening(self) -> None:
        """Begin continuous audio monitoring"""
        
    def stop_listening(self) -> None:
        """Stop audio monitoring"""
        
    def on_wake_word_detected(self, callback: Callable[[], None]) -> None:
        """Register callback for wake-word detection events"""


### Voice Query Processor

**Responsibilities**:
- Capture audio input after wake-word activation
- Detect end of speech (2-second pause or 30-second timeout)
- Transcribe audio to text
- Validate transcription confidence
- Handle transcription errors

**Interface**:
```python
class VoiceQueryProcessor:
    def __init__(self, transcription_model: str):
        """Initialize with speech-to-text model"""
        
    def record_query(self, max_duration: int = 30, pause_threshold: float = 2.0) -> bytes:
        """Record audio until pause or timeout"""
        
    def transcribe(self, audio_data: bytes) -> TranscriptionResult:
        """Convert audio to text with confidence score"""
        
    def is_confident(self, result: TranscriptionResult, threshold: float = 0.7) -> bool:
        """Check if transcription meets confidence threshold"""

@dataclass
class TranscriptionResult:
    text: str
    confidence: float
    language: str
```

### Document Retriever

**Responsibilities**:
- Ingest and process PDF documents
- Chunk text into overlapping segments
- Generate and store embeddings in ChromaDB
- Perform semantic similarity search
- Return relevant chunks with metadata

**Interface**:
```python
class DocumentRetriever:
    def __init__(self, chroma_db_path: str, embedding_model: str):
        """Initialize ChromaDB client and embedding model"""
        
    def ingest_document(self, pdf_path: str) -> None:
        """Extract text, chunk, embed, and store in ChromaDB"""
        
    def search(self, query: str, top_k: int = 5, min_similarity: float = 0.6) -> List[DocumentChunk]:
        """Perform semantic search and return relevant chunks"""
        
    def update_document(self, pdf_path: str) -> None:
        """Re-index an updated document"""

@dataclass
class DocumentChunk:
    text: str
    source: str
    page_number: int
    chunk_index: int
    similarity_score: float
```


### MCP Agent

**Responsibilities**:
- Implement Model Context Protocol for tool registration
- Expose document search tool to Response Generator
- Handle tool invocation requests from LLM
- Format and return search results
- Manage communication between LLM and Document Retriever

**Interface**:
```python
class MCPAgent:
    def __init__(self, document_retriever: DocumentRetriever):
        """Initialize MCP server with document retriever"""
        
    def register_tools(self) -> None:
        """Register available tools following MCP specification"""
        
    def handle_tool_call(self, tool_name: str, arguments: dict) -> ToolResult:
        """Process tool invocation from LLM"""
        
    def search_documents_tool(self, query: str) -> str:
        """MCP tool: Search government documents and return formatted results"""

@dataclass
class ToolResult:
    success: bool
    content: str
    error: Optional[str] = None
```

**MCP Tool Definition**:
```json
{
  "name": "search_documents",
  "description": "Search Malaysian government documents for information relevant to the user's query",
  "parameters": {
    "type": "object",
    "properties": {
      "query": {
        "type": "string",
        "description": "The search query to find relevant document sections"
      }
    },
    "required": ["query"]
  }
}
```

### Response Generator

**Responsibilities**:
- Generate simplified responses using Gemma-SEA-LION-v4-4B-VL
- Invoke document search tool via MCP when needed
- Synthesize answers from retrieved context
- Use Malaysian dialect expressions
- Limit response length to 150 words
- Cite source documents

**Interface**:
```python
class ResponseGenerator:
    def __init__(self, model_name: str, mcp_agent: MCPAgent):
        """Initialize LLM and MCP agent connection"""
        
    def generate_response(self, query: str) -> str:
        """Generate simplified response, invoking tools as needed"""
        
    def format_with_dialect(self, text: str) -> str:
        """Apply Malaysian dialect expressions and colloquialisms"""
        
    def truncate_response(self, text: str, max_words: int = 150) -> str:
        """Ensure response doesn't exceed word limit"""
```


### Text-to-Speech Engine

**Responsibilities**:
- Convert text responses to audio
- Support Bahasa Malaysia and English voices
- Play audio through system output
- Handle interruption by wake-word

**Interface**:
```python
class TextToSpeechEngine:
    def __init__(self, language: str = "ms-MY"):
        """Initialize TTS engine with language preference"""
        
    def speak(self, text: str, interruptible: bool = True) -> None:
        """Convert text to speech and play audio"""
        
    def stop(self) -> None:
        """Stop current audio playback"""
        
    def is_speaking(self) -> bool:
        """Check if audio is currently playing"""
```

### System Orchestrator

**Responsibilities**:
- Initialize and configure all components
- Coordinate component interactions
- Handle errors and fallbacks
- Manage system state transitions
- Provide logging and monitoring

**Interface**:
```python
class InclusiveCitizenSystem:
    def __init__(self, config: SystemConfig):
        """Initialize all components from configuration"""
        
    def start(self) -> None:
        """Start the system and begin listening for wake-word"""
        
    def stop(self) -> None:
        """Gracefully shutdown all components"""
        
    def handle_query(self, query_text: str) -> None:
        """Process a transcribed query through the pipeline"""
        
    def handle_error(self, error: Exception, component: str) -> None:
        """Log error and provide user feedback"""

@dataclass
class SystemConfig:
    porcupine_access_key: str
    chroma_db_path: str
    model_name: str
    documents_directory: str
    tts_language: str
    log_level: str
```

## Data Models

### Audio Processing

```python
@dataclass
class AudioFrame:
    data: bytes
    sample_rate: int
    channels: int
    timestamp: float
```


### Document Processing

```python
@dataclass
class PDFDocument:
    path: str
    filename: str
    total_pages: int
    last_modified: datetime

@dataclass
class TextChunk:
    text: str
    token_count: int
    source_document: str
    page_number: int
    chunk_index: int
    
@dataclass
class Embedding:
    vector: List[float]
    chunk_id: str
    metadata: dict
```

### Query Processing

```python
@dataclass
class Query:
    text: str
    timestamp: datetime
    confidence: float
    language: str

@dataclass
class SearchResult:
    chunks: List[DocumentChunk]
    query: str
    total_results: int
    search_duration: float
```

### Response Generation

```python
@dataclass
class Response:
    text: str
    word_count: int
    sources: List[str]
    generation_time: float
    dialect: str

@dataclass
class SystemState:
    current_state: str  # "idle", "listening", "processing", "speaking"
    last_query: Optional[Query]
    last_response: Optional[Response]
    error_count: int
```

### Configuration and Logging

```python
@dataclass
class ComponentStatus:
    component_name: str
    initialized: bool
    error_message: Optional[str]
    initialization_time: float

@dataclass
class ErrorLog:
    timestamp: datetime
    component: str
    error_type: str
    message: str
    stack_trace: Optional[str]
```


## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system-essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Property 1: Wake-word detection triggers audio feedback

*For any* wake-word detection event, the system should provide audio feedback to confirm activation.

**Validates: Requirements 1.3**

### Property 2: Noise level adjusts sensitivity

*For any* ambient noise level measurement, if the noise exceeds 80 decibels, the wake-word detector should increase its sensitivity threshold.

**Validates: Requirements 1.4**

### Property 3: Activation initiates recording

*For any* wake-word activation event, the voice query processor should begin recording audio input.

**Validates: Requirements 2.1**

### Property 4: Recording respects duration limit

*For any* recording session, the audio capture should not exceed 30 seconds in duration.

**Validates: Requirements 2.2**

### Property 5: Pause detection stops recording

*For any* recording session, if the user pauses for more than 2 seconds, the system should stop recording and begin processing.

**Validates: Requirements 2.3**

### Property 6: Low confidence triggers repeat request

*For any* transcription result with confidence score below 0.7, the system should request the user to repeat their query.

**Validates: Requirements 2.5**

### Property 7: Transcription failure provides error feedback

*For any* transcription failure event, the system should provide audio feedback indicating the error.

**Validates: Requirements 2.6**

### Property 8: Text chunking maintains overlap

*For any* extracted document text, the chunking process should produce segments of 512 tokens with 50 token overlap between consecutive chunks.

**Validates: Requirements 3.3**


### Property 9: Stored chunks include required metadata

*For any* text chunk stored in the vector database, it should include metadata fields for document source, page number, and chunk index.

**Validates: Requirements 3.6**

### Property 10: Document updates trigger re-indexing

*For any* government document that is updated, the document retriever should re-index the document to reflect the changes.

**Validates: Requirements 3.7**

### Property 11: Search requests invoke retriever

*For any* document search request from the response generator, the MCP agent should invoke the document retriever with the search query.

**Validates: Requirements 4.2**

### Property 12: Search results meet validity constraints

*For any* search result set returned by the document retriever, it should contain at most 5 chunks, all chunks should have similarity scores above 0.6, and all chunks should include source metadata.

**Validates: Requirements 4.4, 4.5**

### Property 13: Low similarity returns empty results

*For any* search query where no chunks have similarity scores above 0.6, the document retriever should return an empty result set.

**Validates: Requirements 4.6**

### Property 14: Response length limit enforced

*For any* generated response, the word count should not exceed 150 words.

**Validates: Requirements 5.4**

### Property 15: Unavailable information acknowledged

*For any* query where retrieved information is insufficient or no search results are found, the response should explicitly state that the information is not available in the documents.

**Validates: Requirements 5.6, 7.2**

### Property 16: Responses cite sources

*For any* response generated from retrieved document chunks, the response text should include the source government document name.

**Validates: Requirements 5.7**

### Property 17: Response generation triggers TTS

*For any* simplified response produced by the response generator, the system should invoke text-to-speech conversion.

**Validates: Requirements 6.1**


### Property 18: Wake-word interrupts audio playback

*For any* audio playback in progress, detecting the wake-word "Halo Citizen" should stop the current audio and activate the voice query processor.

**Validates: Requirements 6.4**

### Property 19: Playback completion returns to listening

*For any* audio playback that completes, the system should transition back to the wake-word listening state.

**Validates: Requirements 6.5**

### Property 20: Transcription errors trigger user notification

*For any* voice query processor transcription failure, the system should play an error message asking the user to repeat their query.

**Validates: Requirements 7.1**

### Property 21: Connection failures logged and reported

*For any* MCP agent connection failure to the document retriever, the system should log the error and inform the user of a technical issue.

**Validates: Requirements 7.4**

### Property 22: Error logs include metadata

*For any* component error, the system should log error details including timestamp and component name.

**Validates: Requirements 7.5**

### Property 23: Configuration validation detects issues

*For any* system configuration, the initialization process should validate that required fields (Porcupine access key, ChromaDB path) are present and accessible.

**Validates: Requirements 8.2, 8.3**

### Property 24: Initialization failures handled gracefully

*For any* component initialization failure, the system should log the failure and exit with a non-zero status code.

**Validates: Requirements 8.5**

### Property 25: Local processing only

*For any* voice query processing session, the system should not send data to external servers.

**Validates: Requirements 9.1**

### Property 26: Audio data not persisted

*For any* voice query transcription completion, the recorded audio data should not be stored on disk.

**Validates: Requirements 9.2**


### Property 27: Query content not logged in plain text

*For any* voice query processed by the system, the log entries should not contain the query text in plain text format.

**Validates: Requirements 9.3**

### Property 28: Document access restricted to configured directory

*For any* document retrieval operation, the system should only access government documents from the configured local directory.

**Validates: Requirements 9.4**

## Error Handling

The system implements comprehensive error handling across all components to ensure graceful degradation and clear user feedback.

### Error Categories

**Audio Processing Errors**:
- Wake-word detection failures: Log error, continue listening
- Microphone access denied: Display error message, exit gracefully
- Audio recording failures: Notify user, return to listening state

**Transcription Errors**:
- Low confidence (< 0.7): Play "Please repeat your question" message
- Transcription timeout: Play timeout message, return to listening
- Model loading failure: Log error, exit with status code 1

**Document Retrieval Errors**:
- ChromaDB connection failure: Log error, notify user of technical issue
- No search results: Generate response stating information not available
- Embedding generation failure: Log error, return empty results

**Response Generation Errors**:
- Model inference failure: Log error, play generic error message
- Response timeout (> 10 seconds): Play timeout message, return to listening
- MCP tool call failure: Log error, attempt response without retrieved context

**Text-to-Speech Errors**:
- TTS engine failure: Log error, display text response as fallback
- Audio output device unavailable: Log error, notify user

**Configuration Errors**:
- Missing Porcupine access key: Log error, exit with status code 2
- Invalid ChromaDB path: Log error, exit with status code 3
- Model loading failure: Log error, exit with status code 4
- Invalid configuration format: Log error, exit with status code 5

### Error Logging Format

All errors are logged with the following structure:
```python
{
    "timestamp": "2024-01-15T10:30:45.123Z",
    "component": "DocumentRetriever",
    "error_type": "ConnectionError",
    "message": "Failed to connect to ChromaDB",
    "stack_trace": "...",
    "user_notified": true
}
```

### User Feedback Strategy

- All errors that affect user interaction trigger audio feedback
- Technical errors use simple language: "Sorry, I'm having technical difficulties"
- Recoverable errors provide actionable guidance: "Please repeat your question"
- Critical errors that prevent operation display error message and exit


## Testing Strategy

The testing strategy employs a dual approach combining unit tests for specific scenarios and property-based tests for comprehensive validation of universal behaviors.

### Property-Based Testing

Property-based testing validates that correctness properties hold across a wide range of generated inputs. Each property test will:

- Run a minimum of 100 iterations with randomized inputs
- Reference the corresponding design property in a comment tag
- Use the Hypothesis library for Python property-based testing
- Generate realistic test data (audio frames, documents, queries, etc.)

**Tag Format**: `# Feature: inclusive-citizen, Property {number}: {property_text}`

**Example Property Test**:
```python
from hypothesis import given, strategies as st

# Feature: inclusive-citizen, Property 14: Response length limit enforced
@given(st.text(min_size=1))
def test_response_length_limit(query_text):
    response = response_generator.generate_response(query_text)
    word_count = len(response.split())
    assert word_count <= 150, f"Response exceeded 150 words: {word_count}"
```

**Property Test Coverage**:
- Properties 1-28 each require one property-based test
- Tests should generate edge cases: empty inputs, very long inputs, special characters
- Audio data generators should produce various noise levels and durations
- Document generators should create PDFs with different structures and sizes
- Configuration generators should include valid and invalid combinations

### Unit Testing

Unit tests complement property tests by validating specific examples, integration points, and edge cases.

**Unit Test Focus Areas**:

**Component Integration**:
- Wake-word detector → Voice query processor handoff
- MCP agent → Document retriever communication
- Response generator → TTS engine pipeline
- System orchestrator state transitions

**Specific Examples**:
- Wake-word detection with "Halo Citizen" phrase
- Transcription of sample Malaysian dialect queries
- Search for known government document content
- Response generation with specific retrieved chunks
- TTS conversion of Bahasa Malaysia text

**Edge Cases**:
- Empty audio input
- Extremely long queries (> 30 seconds)
- Documents with no extractable text
- Search queries with no results
- Responses that would exceed 150 words before truncation
- Simultaneous wake-word during audio playback
- Configuration files with missing fields

**Error Conditions**:
- Microphone access denied
- ChromaDB connection timeout
- Model loading failures
- Invalid PDF formats
- Corrupted audio data
- Network unavailability (to verify local processing)

### Integration Testing

Integration tests validate end-to-end system behavior:

- Complete query flow: wake-word → query → search → response → TTS
- Document ingestion and retrieval pipeline
- Error recovery scenarios
- State transitions across multiple queries
- System initialization and shutdown

### Performance Testing

While not property-based, performance tests validate timing requirements:

- Wake-word activation latency (< 500ms)
- Document search response time (< 2 seconds)
- Response generation time (< 5 seconds)
- End-to-end query processing (< 10 seconds for 90% of queries)
- CPU usage during idle listening (< 5%)
- Memory footprint (< 4GB RAM)

### Test Data Requirements

**Audio Test Data**:
- Sample wake-word recordings with various accents
- Query recordings in Bahasa Malaysia and English
- Background noise samples at different decibel levels
- Silent audio for pause detection testing

**Document Test Data**:
- Sample Malaysian government PDFs (anonymized)
- Documents with various page counts and formats
- PDFs with images, tables, and complex layouts
- Corrupted or invalid PDF files for error testing

**Configuration Test Data**:
- Valid configuration files
- Configurations with missing required fields
- Configurations with invalid paths
- Configurations with malformed JSON

### Continuous Testing

- All tests run on every commit
- Property tests use fixed random seeds for reproducibility
- Test coverage target: 80% code coverage
- Critical paths (query processing pipeline) require 95% coverage
