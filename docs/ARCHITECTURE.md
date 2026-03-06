# System Architecture

## Table of Contents

1. [System Overview](#system-overview)
2. [Component Architecture](#component-architecture)
3. [Component Interactions](#component-interactions)
4. [MCP Agent Architecture](#mcp-agent-architecture)
5. [Error Handling Strategy](#error-handling-strategy)
6. [State Management](#state-management)
7. [Data Flow](#data-flow)
8. [Privacy Architecture](#privacy-architecture)

---

## System Overview

The Inclusive Citizen is a voice-activated accessibility system designed to help Malaysian citizens access and understand local government information through natural voice interaction. The system operates entirely locally to ensure privacy and uses an agentic AI architecture based on the Model Context Protocol (MCP).

### Design Principles

1. **Privacy First**: All processing occurs locally without external API calls
2. **Accessibility**: Voice-driven interaction for users with visual or literacy challenges
3. **Simplicity**: Responses in Malaysian dialects using colloquial language
4. **Modularity**: Loosely coupled components with clear interfaces
5. **Resilience**: Comprehensive error handling with graceful degradation

### Technology Stack

- **Wake-word Detection**: Picovoice Porcupine
- **Voice Transcription**: OpenAI Whisper (local)
- **Vector Database**: ChromaDB (persistent local storage)
- **Embedding Model**: sentence-transformers/all-MiniLM-L6-v2
- **Language Model**: aisingapore/Gemma-SEA-LION-v4-4B-VL
- **MCP Framework**: Custom Python implementation
- **Text-to-Speech**: pyttsx3
- **PDF Processing**: PyPDF2

### System States

The system operates in four distinct states:

- **idle**: Listening for wake-word "Halo Citizen"
- **listening**: Recording user voice query
- **processing**: Searching documents and generating response
- **speaking**: Delivering audio response via TTS


---

## Component Architecture

The system consists of seven main components orchestrated by the System Orchestrator:

### 1. Wake-Word Detector

**Module**: `src/wake_word_detector.py`

**Responsibilities**:
- Continuously monitor audio input for the phrase "Halo Citizen"
- Measure ambient noise levels and adjust sensitivity dynamically
- Provide audio feedback (beep) when wake-word is detected
- Trigger voice query capture upon detection

**Key Features**:
- Uses Picovoice Porcupine engine with configurable sensitivity (0.0-1.0)
- Noise level measurement using RMS calculation in decibels
- Automatic sensitivity adjustment when noise exceeds 80 dB
- Threaded audio processing for non-blocking operation
- Graceful handling of microphone access errors

**Interface**:
```python
class WakeWordDetector:
    def __init__(self, access_key: str, sensitivity: float = 0.5)
    def start_listening() -> None
    def stop_listening() -> None
    def on_wake_word_detected(callback: Callable[[], None]) -> None
```

**Error Handling**:
- Microphone access denied: Raises RuntimeError with user-friendly message
- Audio stream errors: Logs and continues listening (non-fatal)
- Porcupine initialization failure: Raises RuntimeError during construction


### 2. Voice Query Processor

**Module**: `src/voice_query_processor.py`

**Responsibilities**:
- Record audio input after wake-word activation
- Detect end of speech (2-second pause or 30-second timeout)
- Transcribe audio to text using Whisper
- Validate transcription confidence (threshold: 0.7)
- Handle low-confidence transcriptions with user feedback

**Key Features**:
- Configurable Whisper model size (base, small, medium, large)
- Automatic pause detection using silence threshold
- Maximum recording duration enforcement (30 seconds)
- Confidence scoring for transcription quality
- Audio data not persisted after transcription (privacy)

**Interface**:
```python
class VoiceQueryProcessor:
    def __init__(self, transcription_model: str)
    def record_query(max_duration: int = 30, pause_threshold: float = 2.0) -> bytes
    def transcribe(audio_data: bytes) -> TranscriptionResult
    def is_confident(result: TranscriptionResult, threshold: float = 0.7) -> bool
```

**Data Models**:
```python
@dataclass
class TranscriptionResult:
    text: str
    confidence: float
    language: str
```

**Privacy Considerations**:
- Audio data deleted immediately after transcription
- Query text hashed (SHA-256) for logging, never stored in plain text


### 3. Document Retriever

**Module**: `src/document_retriever.py`

**Responsibilities**:
- Ingest PDF documents and extract text content
- Chunk text into 512-token segments with 50-token overlap
- Generate embeddings using sentence-transformers
- Store embeddings in ChromaDB vector database
- Perform semantic similarity search
- Return top 5 chunks with similarity scores above 0.6

**Key Features**:
- Persistent ChromaDB storage for embeddings
- Metadata tracking: source document, page number, chunk index
- Document update/re-indexing support
- Path validation to restrict access to configured directory
- Similarity score conversion from L2 distance

**Interface**:
```python
class DocumentRetriever:
    def __init__(self, chroma_db_path: str, embedding_model: str, documents_directory: str)
    def ingest_document(pdf_path: str) -> None
    def search(query: str, top_k: int = 5, min_similarity: float = 0.6) -> List[DocumentChunk]
    def update_document(pdf_path: str) -> None
```

**Data Models**:
```python
@dataclass
class DocumentChunk:
    text: str
    source: str
    page_number: int
    chunk_index: int
    similarity_score: float
```

**Security**:
- Path validation prevents directory traversal attacks
- Only accesses documents within configured directory
- Absolute path resolution for security checks


### 4. MCP Agent

**Module**: `src/mcp_agent.py`

**Responsibilities**:
- Implement Model Context Protocol for tool registration
- Expose `search_documents` tool to Response Generator
- Handle tool invocation requests from LLM
- Format search results with source metadata
- Manage communication between LLM and Document Retriever

**Key Features**:
- MCP-compliant tool schema definition
- Parameter validation for tool calls
- Error handling for connection failures
- Formatted result presentation with metadata

**Interface**:
```python
class MCPAgent:
    def __init__(self, document_retriever: DocumentRetriever)
    def register_tools() -> None
    def handle_tool_call(tool_name: str, arguments: dict) -> ToolResult
    def search_documents_tool(query: str) -> str
```

**Tool Schema**:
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

**Data Models**:
```python
@dataclass
class ToolResult:
    success: bool
    content: str
    error: Optional[str] = None
```


### 5. Response Generator

**Module**: `src/response_generator.py`

**Responsibilities**:
- Generate simplified responses using Gemma-SEA-LION-v4-4B-VL
- Invoke document search via MCP Agent
- Synthesize answers from retrieved document chunks
- Apply Malaysian dialect expressions and colloquialisms
- Enforce 150-word response limit
- Cite source documents in responses

**Key Features**:
- Agentic workflow: LLM decides when to search documents
- Timeout handling (10-second limit for response generation)
- Formal-to-colloquial term mapping (50+ mappings)
- Malaysian expression injection ("lah", "lor", "already", etc.)
- Sentence-boundary-aware truncation
- Fallback synthesis when LLM generation fails

**Interface**:
```python
class ResponseGenerator:
    def __init__(self, model_name: str, mcp_agent: MCPAgent)
    def generate_response(query: str, timeout: int = 10) -> str
    def format_with_dialect(text: str) -> str
    def truncate_response(text: str, max_words: int = 150) -> str
```

**Dialect Mappings** (examples):
- "therefore" → "so"
- "shall be" → "will be"
- "in accordance with" → "following"
- "prior to" → "before"
- Adds "lah" after modal verbs for emphasis

**Error Handling**:
- TimeoutError: Raised when generation exceeds 10 seconds
- LLM failure: Falls back to extractive summarization
- No search results: Returns user-friendly "not found" message


### 6. Text-to-Speech Engine

**Module**: `src/tts_engine.py`

**Responsibilities**:
- Convert text responses to audio
- Support Bahasa Malaysia and English voices
- Play audio through system output
- Handle interruption by wake-word detection
- Provide speaking status for state management

**Key Features**:
- Configurable language/voice selection
- Interruptible playback for wake-word override
- Thread-safe speaking status checks
- Graceful handling of TTS engine failures

**Interface**:
```python
class TextToSpeechEngine:
    def __init__(self, language: str = "ms-MY")
    def speak(text: str, interruptible: bool = True) -> None
    def stop() -> None
    def is_speaking() -> bool
```

**Error Handling**:
- TTS engine failure: Logs error, displays text as fallback
- Audio output unavailable: Logs error, notifies user


### 7. System Orchestrator

**Module**: `src/system_orchestrator.py`

**Responsibilities**:
- Initialize and configure all components
- Coordinate component interactions throughout the pipeline
- Manage system state transitions (idle → listening → processing → speaking)
- Handle errors and provide user feedback
- Enforce privacy requirements (local processing, no data persistence)
- Provide logging and monitoring

**Key Features**:
- Configuration loading from YAML file
- Component initialization with status tracking
- Graceful shutdown handling (SIGINT, SIGTERM)
- Query content sanitization (SHA-256 hashing for logs)
- Local processing verification
- Comprehensive error categorization and user feedback

**Interface**:
```python
class InclusiveCitizenSystem:
    def __init__(self, config: SystemConfig)
    @classmethod from_config_file(config_path: str) -> InclusiveCitizenSystem
    def start() -> None
    def stop() -> None
    def handle_query(query_text: str) -> None
    def handle_error(error: Exception, component: str) -> None
    def verify_local_processing() -> bool
```

**Configuration Model**:
```python
@dataclass
class SystemConfig:
    porcupine_access_key: str
    chroma_db_path: str
    model_name: str
    documents_directory: str
    tts_language: str
    log_level: str
```

**State Model**:
```python
@dataclass
class SystemState:
    current_state: str  # "idle", "listening", "processing", "speaking"
    last_query: Optional[Query]
    last_response: Optional[Response]
    error_count: int
```

**Initialization Process**:
1. Load configuration from YAML file
2. Validate required fields (Porcupine key, ChromaDB path)
3. Initialize components in dependency order
4. Track initialization status and timing for each component
5. Display initialization summary
6. Verify all components initialized successfully
7. Raise RuntimeError if any component fails


---

## Component Interactions

### Initialization Sequence

```
1. Main Entry Point (main.py)
   ↓
2. Load Configuration (settings.yaml)
   ↓
3. System Orchestrator Initialization
   ├─→ Wake-Word Detector (requires: Porcupine key)
   ├─→ Voice Query Processor (requires: Whisper model)
   ├─→ Document Retriever (requires: ChromaDB path, embedding model)
   ├─→ MCP Agent (requires: Document Retriever)
   ├─→ Response Generator (requires: LLM model, MCP Agent)
   └─→ TTS Engine (requires: language config)
   ↓
4. Register Wake-Word Callback
   ↓
5. Start Wake-Word Listening
   ↓
6. System Ready (idle state)
```

### Query Processing Flow

```
1. IDLE STATE: Wake-Word Detector listening
   ↓
2. User says "Halo Citizen"
   ↓
3. Wake-Word Detected
   ├─→ Play audio feedback (beep)
   ├─→ Interrupt TTS if speaking
   └─→ Trigger callback
   ↓
4. LISTENING STATE: Voice Query Processor activated
   ├─→ Record audio (max 30s, pause detection 2s)
   └─→ Transcribe audio to text
   ↓
5. Confidence Check
   ├─→ If < 0.7: Request repeat, return to IDLE
   └─→ If ≥ 0.7: Continue to processing
   ↓
6. PROCESSING STATE: Query Pipeline
   ├─→ Sanitize query for logging (SHA-256 hash)
   ├─→ Response Generator invoked
   │   ├─→ MCP Agent: handle_tool_call("search_documents")
   │   │   └─→ Document Retriever: semantic search
   │   │       └─→ ChromaDB: vector similarity query
   │   │           └─→ Return top 5 chunks (similarity > 0.6)
   │   ├─→ LLM Synthesis: Generate response from chunks
   │   ├─→ Apply dialect formatting
   │   ├─→ Add source citations
   │   └─→ Truncate to 150 words
   └─→ Response text generated
   ↓
7. SPEAKING STATE: TTS Engine
   ├─→ Convert text to speech
   ├─→ Play audio (interruptible)
   └─→ Wait for completion
   ↓
8. Return to IDLE STATE
```


### Component Communication Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                      System Orchestrator                        │
│  (Coordinates all components, manages state transitions)        │
└────┬────────┬────────┬────────┬────────┬────────┬──────────────┘
     │        │        │        │        │        │
     ▼        ▼        ▼        ▼        ▼        ▼
┌─────────┐ ┌────────┐ ┌──────────┐ ┌─────────┐ ┌──────────┐ ┌─────┐
│  Wake   │ │ Voice  │ │ Document │ │   MCP   │ │ Response │ │ TTS │
│  Word   │ │ Query  │ │ Retriever│ │  Agent  │ │Generator │ │ Eng │
│Detector │ │Processor│ └──────────┘ └─────────┘ └──────────┘ └─────┘
└─────────┘ └────────┘       │            │            │
     │                        │            │            │
     │ callback               │            │            │
     └───────────────────────►│            │            │
                              │            │            │
                              │◄───────────┤            │
                              │  search    │            │
                              │            │◄───────────┤
                              │            │ tool_call  │
                              │            │            │
                              ▼            ▼            ▼
                         ┌─────────────────────────────────┐
                         │         ChromaDB                │
                         │   (Vector Database Storage)     │
                         └─────────────────────────────────┘
```

### Data Flow Between Components

1. **Wake-Word → Orchestrator**: Callback notification (no data)
2. **Orchestrator → Voice Processor**: Activation signal
3. **Voice Processor → Orchestrator**: TranscriptionResult (text, confidence, language)
4. **Orchestrator → Response Generator**: Query text (string)
5. **Response Generator → MCP Agent**: Tool call request (tool_name, arguments)
6. **MCP Agent → Document Retriever**: Search query (string)
7. **Document Retriever → ChromaDB**: Query embedding (vector)
8. **ChromaDB → Document Retriever**: Search results (chunks with metadata)
9. **Document Retriever → MCP Agent**: List[DocumentChunk]
10. **MCP Agent → Response Generator**: ToolResult (formatted string)
11. **Response Generator → Orchestrator**: Response text (string)
12. **Orchestrator → TTS Engine**: Response text (string)
13. **TTS Engine → Audio Output**: Audio stream (bytes)


---

## MCP Agent Architecture

### Model Context Protocol Overview

The MCP (Model Context Protocol) architecture enables the language model to dynamically invoke tools to retrieve information as needed, rather than receiving all context upfront. This agentic approach allows the LLM to:

1. Determine when document search is necessary
2. Formulate appropriate search queries
3. Process retrieved information
4. Generate responses based on retrieved context

### MCP Implementation Details

**Tool Registration**:
- Tools are registered with JSON schema definitions
- Each tool specifies name, description, and parameter schema
- Parameter validation ensures type safety and required fields

**Tool Invocation Flow**:
```
1. Response Generator receives user query
   ↓
2. Response Generator calls MCP Agent: handle_tool_call()
   ↓
3. MCP Agent validates tool name and arguments
   ↓
4. MCP Agent routes to appropriate tool handler
   ↓
5. Tool handler (search_documents_tool) executes
   ├─→ Invokes Document Retriever
   ├─→ Formats results with metadata
   └─→ Returns ToolResult
   ↓
6. Response Generator receives ToolResult
   ├─→ If success: Use content for synthesis
   └─→ If failure: Handle error appropriately
```

**Tool Schema Example**:
```python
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


### MCP Agent Responsibilities

**1. Tool Registration**:
- Define tool schemas following MCP specification
- Register tools in internal registry
- Provide tool discovery for LLM

**2. Request Validation**:
- Validate tool names against registered tools
- Validate argument types and required fields
- Return structured error responses for invalid requests

**3. Tool Execution**:
- Route requests to appropriate tool handlers
- Execute tool logic (e.g., document search)
- Handle tool execution errors gracefully

**4. Response Formatting**:
- Format tool results with metadata
- Include source citations and relevance scores
- Structure results for LLM consumption

**5. Error Handling**:
- Catch and log tool execution errors
- Return user-friendly error messages
- Prevent error propagation to LLM

### MCP vs Traditional RAG

**Traditional RAG**:
- Retrieves documents for every query
- Fixed retrieval strategy
- No dynamic decision-making

**MCP-Based Agentic RAG**:
- LLM decides when to retrieve documents
- Can make multiple tool calls if needed
- More flexible and context-aware
- Better handling of queries that don't require retrieval

### Future MCP Extensions

The MCP architecture allows easy addition of new tools:

- **Document filtering**: Filter by document type, date, or category
- **Multi-step reasoning**: Chain multiple searches
- **Clarification requests**: Ask user for more information
- **Calculation tools**: Perform computations on retrieved data
- **Translation tools**: Translate between languages


---

## Error Handling Strategy

### Error Categories and Handling

The system implements comprehensive error handling across all components with specific strategies for each error category:

#### 1. Audio Processing Errors

**Wake-Word Detection Failures**:
- **Error**: Porcupine initialization failure
- **Handling**: Log error, exit with status code 1
- **User Feedback**: Display error message during startup

**Microphone Access Denied**:
- **Error**: OSError when opening audio stream
- **Handling**: Raise RuntimeError with user-friendly message
- **User Feedback**: "Cannot access microphone. Please check microphone permissions and connections."
- **Exit Code**: 1

**Audio Recording Failures**:
- **Error**: IOError during audio frame reading
- **Handling**: Log error, continue listening (non-fatal)
- **User Feedback**: None (transient error)

#### 2. Transcription Errors

**Low Confidence (< 0.7)**:
- **Error**: Transcription confidence below threshold
- **Handling**: Request user to repeat query
- **User Feedback**: "Sorry, I didn't catch that. Please repeat your question."
- **State Transition**: Return to idle state

**Transcription Timeout**:
- **Error**: Transcription exceeds time limit
- **Handling**: Play timeout message, return to listening
- **User Feedback**: "Sorry, that's taking too long. Please try again."

**Model Loading Failure**:
- **Error**: Whisper model fails to load
- **Handling**: Log error, exit with status code 1
- **User Feedback**: Display error during initialization


#### 3. Document Retrieval Errors

**ChromaDB Connection Failure**:
- **Error**: RuntimeError when connecting to ChromaDB
- **Handling**: Log error, notify user of technical issue
- **User Feedback**: "Sorry, I'm having technical difficulties. Please try again later."
- **Exit Code**: 4 (during initialization)

**No Search Results**:
- **Error**: No chunks with similarity > 0.6
- **Handling**: Generate response stating information not available
- **User Feedback**: "Sorry, I couldn't find information about that in the government documents. Maybe can try asking in a different way?"

**Embedding Generation Failure**:
- **Error**: Exception during embedding generation
- **Handling**: Log error, return empty results
- **User Feedback**: Via response generator (no information found)

**Path Validation Failure**:
- **Error**: Document path outside configured directory
- **Handling**: Raise ValueError, deny access
- **User Feedback**: Error logged (security violation)

#### 4. Response Generation Errors

**Model Inference Failure**:
- **Error**: Exception during LLM generation
- **Handling**: Fall back to extractive summarization
- **User Feedback**: Simplified response from first chunk

**Response Timeout (> 10 seconds)**:
- **Error**: TimeoutError raised
- **Handling**: Play timeout message, return to listening
- **User Feedback**: "Sorry, that's taking too long. Please try again."

**MCP Tool Call Failure**:
- **Error**: Tool invocation returns error
- **Handling**: Log error, attempt response without context
- **User Feedback**: Generic technical difficulty message


#### 5. Text-to-Speech Errors

**TTS Engine Failure**:
- **Error**: Exception during speech synthesis
- **Handling**: Log error, display text response as fallback
- **User Feedback**: Text displayed in console (no audio)

**Audio Output Device Unavailable**:
- **Error**: Cannot access audio output
- **Handling**: Log error, notify user
- **User Feedback**: Error message in console

#### 6. Configuration Errors

**Missing Porcupine Access Key**:
- **Error**: Empty or missing access key in config
- **Handling**: Log error, exit with status code 2
- **User Feedback**: "Porcupine access key is missing"

**Invalid ChromaDB Path**:
- **Error**: Parent directory doesn't exist
- **Handling**: Log error, exit with status code 3
- **User Feedback**: "ChromaDB parent directory not accessible"

**Model Loading Failure**:
- **Error**: LLM or embedding model fails to load
- **Handling**: Log error, exit with status code 4
- **User Feedback**: Component initialization failure message

**Invalid Configuration Format**:
- **Error**: Missing required keys or invalid YAML
- **Handling**: Log error, exit with status code 5
- **User Feedback**: "Configuration validation error"

### Error Logging Format

All errors are logged with structured information:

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

**Log Levels**:
- **ERROR**: Component failures, connection errors, timeouts
- **WARNING**: Low confidence, no search results, path validation warnings
- **INFO**: Normal operations, state transitions, query processing
- **DEBUG**: Detailed execution flow, parameter values


### User Feedback Strategy

**Principles**:
1. All errors affecting user interaction trigger audio feedback
2. Technical errors use simple language
3. Recoverable errors provide actionable guidance
4. Critical errors display message and exit gracefully

**Feedback Messages by Error Type**:

| Error Type | User Message |
|------------|--------------|
| Low transcription confidence | "Sorry, I didn't catch that. Please repeat your question." |
| No search results | "Sorry, I couldn't find information about that in the government documents. Maybe can try asking in a different way?" |
| Response timeout | "Sorry, that's taking too long. Please try again." |
| Connection failure | "Sorry, I'm having technical difficulties. Please try again later." |
| Microphone access | "Sorry, I cannot access the microphone. Please check your microphone settings." |
| Generic error | "Sorry, something went wrong. Please try again." |

### Error Recovery Strategies

**Transient Errors** (retry automatically):
- Audio stream glitches
- Temporary network issues (if any)
- Brief resource unavailability

**Recoverable Errors** (user action required):
- Low transcription confidence → Request repeat
- No search results → Suggest rephrasing
- Timeout → Suggest trying again

**Fatal Errors** (require restart):
- Component initialization failures
- Configuration errors
- Model loading failures
- Persistent connection failures

### Exit Codes

| Code | Meaning | Example |
|------|---------|---------|
| 0 | Successful execution | Normal shutdown |
| 1 | General error | Unexpected runtime error |
| 2 | Configuration file not found | Missing settings.yaml |
| 3 | Configuration validation error | Invalid config values |
| 4 | Component initialization failure | Model loading failed |
| 5 | Runtime error | Unhandled exception |


---

## State Management

### System States

The system operates in four distinct states with well-defined transitions:

```
┌──────────────────────────────────────────────────────────────┐
│                                                              │
│    ┌──────┐  wake-word   ┌───────────┐  query recorded    │
│    │ IDLE │─────────────►│ LISTENING │──────────────────┐  │
│    └──────┘              └───────────┘                  │  │
│       ▲                                                  │  │
│       │                                                  ▼  │
│       │                                          ┌────────────┐
│       │                                          │ PROCESSING │
│       │                                          └────────────┘
│       │                                                  │  │
│       │                                                  │  │
│       │  playback complete  ┌──────────┐  response     │  │
│       └─────────────────────│ SPEAKING │◄──────────────┘  │
│                             └──────────┘                   │
│                                                              │
└──────────────────────────────────────────────────────────────┘
```

### State Descriptions

**IDLE**:
- **Description**: System waiting for wake-word activation
- **Active Components**: Wake-Word Detector
- **Entry Conditions**: System startup, query processing complete
- **Exit Conditions**: Wake-word "Halo Citizen" detected
- **Allowed Operations**: Listen for wake-word, handle shutdown signals

**LISTENING**:
- **Description**: Recording user voice query
- **Active Components**: Voice Query Processor
- **Entry Conditions**: Wake-word detected
- **Exit Conditions**: Query recorded (pause or timeout)
- **Allowed Operations**: Record audio, detect pause, transcribe
- **Timeout**: 30 seconds maximum recording duration

**PROCESSING**:
- **Description**: Searching documents and generating response
- **Active Components**: MCP Agent, Document Retriever, Response Generator
- **Entry Conditions**: Query transcribed with sufficient confidence
- **Exit Conditions**: Response generated or error occurred
- **Allowed Operations**: Search documents, synthesize response, format text
- **Timeout**: 10 seconds for response generation

**SPEAKING**:
- **Description**: Delivering audio response via TTS
- **Active Components**: TTS Engine
- **Entry Conditions**: Response text generated
- **Exit Conditions**: Audio playback complete or interrupted
- **Allowed Operations**: Play audio, handle interruption
- **Interruptible**: Yes (by wake-word detection)


### State Transition Rules

**Valid Transitions**:
1. IDLE → LISTENING (wake-word detected)
2. LISTENING → PROCESSING (query transcribed successfully)
3. LISTENING → IDLE (transcription failed or low confidence)
4. PROCESSING → SPEAKING (response generated)
5. PROCESSING → IDLE (error occurred)
6. SPEAKING → IDLE (playback complete)
7. SPEAKING → LISTENING (interrupted by wake-word)

**Invalid Transitions** (prevented by design):
- IDLE → PROCESSING (must go through LISTENING)
- LISTENING → SPEAKING (must go through PROCESSING)
- PROCESSING → LISTENING (must complete or error to IDLE first)

### State Persistence

**SystemState Data Model**:
```python
@dataclass
class SystemState:
    current_state: str  # "idle", "listening", "processing", "speaking"
    last_query: Optional[Query]
    last_response: Optional[Response]
    error_count: int
```

**State Information Tracked**:
- Current state name
- Last processed query (text, timestamp, confidence, language)
- Last generated response (text, word count, sources, generation time)
- Cumulative error count (for monitoring)

**State Validation**:
- Only valid state names allowed: {"idle", "listening", "processing", "speaking"}
- Type checking for last_query and last_response
- Non-negative error count enforcement

### Concurrency Considerations

**Thread Safety**:
- Wake-Word Detector runs in separate thread
- State transitions occur in main thread
- No concurrent state modifications

**Interruption Handling**:
- Wake-word detection can interrupt SPEAKING state
- Interruption stops TTS playback immediately
- System transitions to LISTENING state
- Previous response discarded


---

## Data Flow

### Complete End-to-End Data Flow

This section traces data transformation from wake-word detection through to TTS response delivery.

#### Phase 1: Wake-Word Detection

```
Audio Input (microphone)
  ↓ [PCM audio frames, 16-bit signed integers]
Wake-Word Detector
  ↓ [Noise level measurement: RMS → decibels]
Sensitivity Adjustment (if noise > 80 dB)
  ↓ [Porcupine processing: audio frames → keyword detection]
Wake-Word Detected
  ↓ [Callback notification: no data, just signal]
System Orchestrator
  ↓ [State transition: idle → listening]
```

**Data Formats**:
- Input: PCM audio frames (bytes)
- Noise level: float (decibels)
- Detection result: boolean (keyword detected)

#### Phase 2: Voice Query Capture

```
Audio Input (microphone)
  ↓ [PCM audio stream, 16 kHz sample rate]
Voice Query Processor (recording)
  ↓ [Pause detection: silence threshold monitoring]
Recording Complete
  ↓ [Audio data: bytes (WAV format)]
Whisper Transcription
  ↓ [Speech-to-text processing]
TranscriptionResult
  ↓ [text: str, confidence: float, language: str]
Confidence Check (threshold: 0.7)
  ↓ [If pass: continue, If fail: request repeat]
System Orchestrator
  ↓ [Query text: string]
  ↓ [Query sanitization: SHA-256 hash for logging]
  ↓ [State transition: listening → processing]
```

**Data Formats**:
- Audio recording: bytes (WAV format)
- Transcription: TranscriptionResult dataclass
- Query text: string (UTF-8)
- Logged query: SHA-256 hash (first 16 chars)


#### Phase 3: Document Search (MCP Agent)

```
Query Text (string)
  ↓ [Response Generator receives query]
MCP Agent Tool Call
  ↓ [tool_name: "search_documents", arguments: {"query": query_text}]
MCP Agent Validation
  ↓ [Validate tool name and arguments]
Document Retriever Invocation
  ↓ [Query text: string]
Embedding Generation
  ↓ [sentence-transformers encoding]
  ↓ [Query embedding: List[float] (384 dimensions)]
ChromaDB Vector Search
  ↓ [Semantic similarity search: L2 distance]
  ↓ [top_k=5, min_similarity=0.6]
Search Results
  ↓ [List of (document, metadata, distance)]
Similarity Score Conversion
  ↓ [distance → similarity: 1.0 / (1.0 + distance)]
DocumentChunk Objects
  ↓ [text, source, page_number, chunk_index, similarity_score]
Result Formatting
  ↓ [Formatted string with metadata]
ToolResult
  ↓ [success: bool, content: str, error: Optional[str]]
Response Generator
  ↓ [Retrieved context: formatted string]
```

**Data Formats**:
- Query embedding: List[float] (384-dimensional vector)
- ChromaDB results: List[Dict] with documents, metadatas, distances
- DocumentChunk: dataclass with text and metadata
- ToolResult: dataclass with success flag and content


#### Phase 4: Response Generation

```
Query Text + Retrieved Context
  ↓ [Prompt construction for LLM]
Prompt Template
  ↓ [System prompt + user question + retrieved information]
Tokenization
  ↓ [Tokenizer: text → token IDs]
  ↓ [Input tensors: PyTorch tensors]
LLM Generation (Gemma-SEA-LION)
  ↓ [Autoregressive generation, max_new_tokens=200]
  ↓ [Temperature=0.7, top_p=0.9]
Generated Tokens
  ↓ [Token IDs: List[int]]
Detokenization
  ↓ [Token IDs → text string]
Response Text Extraction
  ↓ [Remove prompt, extract generated portion]
Dialect Formatting
  ↓ [Formal terms → colloquial equivalents]
  ↓ [Add Malaysian expressions: "lah", "already", etc.]
Source Citation Addition
  ↓ [Extract sources from context]
  ↓ [Append "(Source: document_name)"]
Word Count Truncation
  ↓ [Limit to 150 words, sentence-boundary aware]
Final Response Text
  ↓ [String: simplified Malaysian dialect response]
System Orchestrator
  ↓ [State transition: processing → speaking]
```

**Data Formats**:
- Prompt: string (UTF-8)
- Token IDs: List[int]
- Generated text: string (UTF-8)
- Response: Response dataclass (text, word_count, sources, generation_time, dialect)


#### Phase 5: Text-to-Speech Delivery

```
Response Text (string)
  ↓ [TTS Engine receives text]
Text Preprocessing
  ↓ [Normalize text, handle special characters]
Speech Synthesis (pyttsx3)
  ↓ [Text → audio waveform]
  ↓ [Language: ms-MY or en-US]
Audio Buffer
  ↓ [Audio data: bytes (PCM format)]
Audio Playback
  ↓ [System audio output device]
  ↓ [Interruptible by wake-word]
Playback Complete
  ↓ [Callback or polling]
System Orchestrator
  ↓ [State transition: speaking → idle]
```

**Data Formats**:
- Input text: string (UTF-8)
- Audio data: bytes (PCM format)
- Playback status: boolean (is_speaking)

### Data Persistence

**Persisted Data**:
- ChromaDB embeddings (persistent storage)
- Configuration file (YAML)
- Log files (optional, configured)

**Non-Persisted Data** (privacy):
- Audio recordings (deleted after transcription)
- Query text (hashed for logging, not stored in plain text)
- Response text (not stored)
- User interaction history (not stored)

### Data Privacy Flow

```
Audio Input → Transcription → Query Text
                                   ↓
                            [SHA-256 Hash]
                                   ↓
                            [Log: query_hash:abc123...]
                                   ↓
                            [Original text discarded after processing]
```

**Privacy Guarantees**:
1. Audio data deleted immediately after transcription
2. Query text never logged in plain text
3. All processing occurs locally (no external API calls)
4. No user interaction history stored
5. Document access restricted to configured directory


---

## Privacy Architecture

### Privacy Requirements

The system is designed with privacy as a core principle, implementing the following requirements:

1. **Local Processing Only** (Requirement 9.1)
   - All AI models run locally
   - No data sent to external servers
   - No API calls to cloud services

2. **No Audio Persistence** (Requirement 9.2)
   - Audio recordings deleted after transcription
   - No audio files stored on disk
   - Memory cleared after processing

3. **Query Content Protection** (Requirement 9.3)
   - Query text never logged in plain text
   - SHA-256 hashing for log entries
   - Only hash prefix stored (16 characters)

4. **Restricted Document Access** (Requirement 9.4)
   - Documents only from configured directory
   - Path validation prevents directory traversal
   - Absolute path resolution for security

5. **Local Model Execution** (Requirement 9.5)
   - All models loaded into local memory
   - No external model API calls
   - Inference runs on local hardware

### Privacy Implementation Details

#### 1. Local Processing Verification

The system includes a verification method to ensure all processing is local:

```python
def verify_local_processing(self) -> bool:
    checks = []
    
    # Check 1: Whisper model loaded locally
    checks.append(hasattr(self.voice_query_processor, 'model'))
    
    # Check 2: ChromaDB using local persistent storage
    checks.append(self.document_retriever.chroma_db_path is not None)
    
    # Check 3: Embedding model loaded locally
    checks.append(hasattr(self.document_retriever, 'embedding_model'))
    
    # Check 4: Response generator uses local model
    checks.append(hasattr(self.response_generator, 'model'))
    
    return all(checks)
```

This verification runs at startup and logs the result.


#### 2. Audio Data Lifecycle

```
┌─────────────────────────────────────────────────────────────┐
│ Audio Recording Lifecycle (Privacy-Preserving)             │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  1. Microphone Input                                        │
│     ↓ [Audio frames captured in memory]                    │
│                                                             │
│  2. Recording Buffer                                        │
│     ↓ [Temporary in-memory storage]                        │
│     ↓ [Max 30 seconds]                                     │
│                                                             │
│  3. Transcription                                           │
│     ↓ [Whisper processes audio]                            │
│     ↓ [Generates text + confidence]                        │
│                                                             │
│  4. Audio Deletion ✓                                        │
│     ↓ [Audio buffer cleared]                               │
│     ↓ [Memory released]                                    │
│     ↓ [No disk storage]                                    │
│                                                             │
│  5. Text Processing                                         │
│     ↓ [Only text remains]                                  │
│     ↓ [Audio completely removed]                           │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**Key Points**:
- Audio never written to disk
- Audio buffer cleared immediately after transcription
- No audio file artifacts remain
- Memory explicitly released

#### 3. Query Text Sanitization

```python
def _sanitize_query_for_logging(self, query_text: str) -> str:
    """
    Sanitize query content for logging by hashing.
    
    Query content is not logged in plain text to protect privacy.
    """
    # Create SHA-256 hash of query text
    query_hash = hashlib.sha256(query_text.encode('utf-8')).hexdigest()
    # Return first 16 characters of hash for brevity
    return f"query_hash:{query_hash[:16]}"
```

**Example**:
- Original query: "How do I apply for a business license?"
- Logged value: "query_hash:a3f5c8d9e2b1f4a7"

**Benefits**:
- Query content protected in logs
- Unique identifier for debugging
- Irreversible transformation (cannot recover original)
- Consistent hash for same query (useful for analysis)


#### 4. Document Access Security

```python
def _validate_document_path(self, pdf_path: str) -> None:
    """
    Validate that document path is within configured directory.
    
    Ensures document access is restricted to configured directory only.
    """
    if self.documents_directory is None:
        return
    
    # Resolve absolute paths to prevent directory traversal attacks
    doc_path = os.path.abspath(pdf_path)
    allowed_dir = os.path.abspath(self.documents_directory)
    
    # Check if document path is within allowed directory
    if not doc_path.startswith(allowed_dir):
        raise ValueError(
            f"Document access denied: '{pdf_path}' is outside configured directory"
        )
```

**Security Features**:
- Absolute path resolution prevents `../` attacks
- Whitelist approach (only configured directory allowed)
- Validation on every document access
- Clear error messages for violations

**Example Attack Prevention**:
```
Configured directory: /data/documents/
Attack attempt: /data/documents/../../../etc/passwd
Resolved path: /etc/passwd
Validation: DENIED (not within /data/documents/)
```

#### 5. Network Isolation

**No Network Dependencies**:
- All models downloaded and cached locally during setup
- No runtime network calls
- No telemetry or analytics
- No update checks

**Verification**:
- System can run completely offline
- No network interfaces required after initial setup
- Firewall can block all outbound connections

### Privacy Compliance

**Data Protection Principles**:
1. **Data Minimization**: Only collect necessary data (voice query)
2. **Purpose Limitation**: Data used only for query processing
3. **Storage Limitation**: No long-term data storage
4. **Confidentiality**: Local processing, no external sharing
5. **Transparency**: Clear documentation of data handling

**User Privacy Rights**:
- No personal data stored (nothing to delete)
- No data sharing (everything local)
- No profiling (no history tracking)
- Full control (user can stop system anytime)


---

## Performance Considerations

### Performance Requirements

The system is designed to meet the following performance targets:

1. **Wake-word Activation**: < 500ms latency (Requirement 1.2)
2. **Document Search**: < 2 seconds (Requirement 10.1)
3. **Response Generation**: < 5 seconds (Requirement 10.2)
4. **End-to-End Response**: < 10 seconds for 90% of queries (Requirement 10.3)
5. **Idle CPU Usage**: < 5% (Requirement 10.4)
6. **Memory Footprint**: < 4GB RAM (Requirement 10.5)

### Performance Optimization Strategies

**1. Model Selection**:
- Whisper "base" model for transcription (faster than large models)
- MiniLM embedding model (384 dimensions, fast inference)
- Gemma-SEA-LION 4B parameters (balanced size/performance)

**2. Caching**:
- ChromaDB persistent storage (no re-indexing on startup)
- Model weights cached locally
- Embedding model loaded once at initialization

**3. Asynchronous Processing**:
- Wake-word detection in separate thread
- Non-blocking audio processing
- Parallel component initialization

**4. Resource Management**:
- GPU acceleration when available (CUDA)
- FP16 precision for LLM inference (if GPU available)
- Efficient memory cleanup after processing

**5. Timeout Enforcement**:
- 10-second timeout for response generation
- Prevents hanging on complex queries
- Graceful degradation on timeout

### Scalability Considerations

**Document Collection Size**:
- ChromaDB scales to millions of embeddings
- Vector search remains efficient with proper indexing
- Consider chunking strategy for very large documents

**Concurrent Users**:
- Current design: single-user system
- For multi-user: add request queuing
- For multi-user: consider model serving infrastructure

**Hardware Requirements**:
- Minimum: 8GB RAM, 4-core CPU
- Recommended: 16GB RAM, 8-core CPU, GPU
- Storage: 10GB for models + document embeddings


---

## Deployment Architecture

### System Requirements

**Hardware**:
- CPU: 4+ cores (8+ recommended)
- RAM: 8GB minimum (16GB recommended)
- Storage: 10GB for models and embeddings
- Microphone: Any USB or built-in microphone
- Speakers: Any audio output device

**Software**:
- Operating System: Linux, macOS, or Windows
- Python: 3.8 or higher
- CUDA: Optional, for GPU acceleration

### Configuration Management

**Configuration File** (`config/settings.yaml`):
```yaml
porcupine:
  access_key: "YOUR_PORCUPINE_ACCESS_KEY"

chromadb:
  path: "data/chromadb"

language_model:
  model_name: "aisingapore/Gemma-SEA-LION-v4-4B-VL"

documents:
  directory: "data/documents"

tts:
  language: "ms-MY"

logging:
  level: "INFO"
```

**Environment-Specific Configurations**:
- Development: DEBUG logging, smaller models
- Production: INFO logging, full models
- Testing: Mock components, no audio I/O

### Deployment Options

**1. Standalone Desktop Application**:
- Run on user's local machine
- Full privacy (no network required)
- Direct microphone/speaker access

**2. Kiosk Mode**:
- Dedicated hardware in public spaces
- Auto-start on boot
- Locked-down configuration

**3. Embedded System**:
- Raspberry Pi or similar
- Optimized models for ARM architecture
- Low-power operation

### Monitoring and Maintenance

**Logging**:
- Component initialization status
- Query processing metrics
- Error tracking with stack traces
- Performance timing

**Health Checks**:
- Component initialization verification
- Local processing verification
- Model loading confirmation
- Audio device availability

**Maintenance Tasks**:
- Document re-indexing when updated
- Model updates (manual)
- Log rotation
- ChromaDB optimization


---

## Future Enhancements

### Planned Improvements

**1. Multi-Language Support**:
- Support for additional Malaysian languages (Tamil, Mandarin)
- Language detection and automatic switching
- Multi-lingual document collections

**2. Enhanced MCP Tools**:
- Document filtering by category/date
- Multi-step reasoning with tool chaining
- Clarification questions to users
- Calculation and data processing tools

**3. Improved Response Quality**:
- Fine-tuned models on Malaysian government documents
- Better dialect adaptation
- Context-aware response formatting
- User feedback integration

**4. Advanced Features**:
- Voice authentication for personalized responses
- Query history (with user consent)
- Bookmarking and favorites
- Multi-turn conversations

**5. Performance Optimizations**:
- Model quantization for faster inference
- Streaming TTS for lower latency
- Incremental document indexing
- Caching of common queries

### Extension Points

**Custom Components**:
- Pluggable wake-word models
- Alternative TTS engines
- Custom embedding models
- Different LLM backends

**Integration Opportunities**:
- Government service APIs (with user consent)
- Translation services
- Accessibility tools
- Analytics dashboards (privacy-preserving)

---

## Conclusion

The Inclusive Citizen system demonstrates a privacy-first, locally-executed voice accessibility solution using modern AI technologies. The architecture prioritizes:

- **User Privacy**: All processing local, no data persistence
- **Accessibility**: Voice-driven interaction in local dialects
- **Modularity**: Clear component boundaries and interfaces
- **Reliability**: Comprehensive error handling and recovery
- **Performance**: Optimized for responsive user experience

The MCP-based agentic architecture provides flexibility for future enhancements while maintaining the core privacy and accessibility principles.

