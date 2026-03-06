# Requirements Document

## Introduction

The Inclusive Citizen is a voice-activated accessibility system designed to help Malaysian citizens access and understand local government information. The system uses wake-word detection to activate, processes voice queries, retrieves relevant information from government PDF documents using Retrieval-Augmented Generation (RAG), and delivers simplified responses in local Malaysian dialects. The system is built as an Agentic AI using the Model Context Protocol (MCP) architecture, enabling the language model to dynamically search documents as needed.

## Glossary

- **Inclusive_Citizen_System**: The complete voice-activated accessibility application
- **Wake_Word_Detector**: The Picovoice Porcupine component that listens for the trigger phrase "Halo Citizen"
- **Voice_Query_Processor**: The component that captures and transcribes user voice input after wake-word detection
- **Document_Retriever**: The RAG component using ChromaDB that searches government PDF documents
- **Response_Generator**: The aisingapore/Gemma-SEA-LION-v4-4B-VL model that generates simplified responses
- **MCP_Agent**: The Model Context Protocol agent that orchestrates tool calls for document search
- **Government_Document**: PDF files containing local Malaysian government information
- **Local_Dialect**: Malaysian language variants including Manglish, Bahasa Malaysia colloquialisms, and regional expressions
- **Voice_Query**: The spoken question from the user after wake-word activation
- **Simplified_Response**: The answer generated in local dialect that is easier to understand than formal government language

## Requirements

### Requirement 1: Wake-Word Detection

**User Story:** As a Malaysian citizen with accessibility needs, I want to activate the system hands-free using a voice trigger, so that I can access government information without physical interaction.

#### Acceptance Criteria

1. THE Wake_Word_Detector SHALL continuously listen for the phrase "Halo Citizen"
2. WHEN the phrase "Halo Citizen" is detected, THE Wake_Word_Detector SHALL activate the Voice_Query_Processor within 500ms
3. WHEN the phrase "Halo Citizen" is detected, THE Inclusive_Citizen_System SHALL provide audio feedback to confirm activation
4. IF background noise exceeds 80 decibels, THEN THE Wake_Word_Detector SHALL increase sensitivity thresholds to reduce false positives
5. THE Wake_Word_Detector SHALL use the Picovoice Porcupine engine for wake-word detection

### Requirement 2: Voice Query Capture

**User Story:** As a user, I want to ask questions in my natural speaking voice, so that I can get information without typing.

#### Acceptance Criteria

1. WHEN the Wake_Word_Detector activates the Voice_Query_Processor, THE Voice_Query_Processor SHALL begin recording audio input
2. THE Voice_Query_Processor SHALL record audio for a maximum duration of 30 seconds
3. WHEN the user pauses for more than 2 seconds, THE Voice_Query_Processor SHALL stop recording and process the Voice_Query
4. THE Voice_Query_Processor SHALL transcribe the recorded audio into text
5. IF the transcription confidence score is below 0.7, THEN THE Inclusive_Citizen_System SHALL request the user to repeat the query
6. WHEN transcription fails, THE Inclusive_Citizen_System SHALL provide audio feedback indicating the error

### Requirement 3: Document Indexing and Storage

**User Story:** As a system administrator, I want government PDF documents to be indexed and stored efficiently, so that information can be retrieved quickly.

#### Acceptance Criteria

1. THE Document_Retriever SHALL ingest Government_Documents in PDF format
2. THE Document_Retriever SHALL extract text content from Government_Documents
3. THE Document_Retriever SHALL chunk extracted text into segments of 512 tokens with 50 token overlap
4. THE Document_Retriever SHALL generate embeddings for each text chunk
5. THE Document_Retriever SHALL store embeddings in ChromaDB vector database
6. THE Document_Retriever SHALL store metadata including document source, page number, and chunk index for each embedding
7. WHEN a Government_Document is updated, THE Document_Retriever SHALL re-index the updated document

### Requirement 4: MCP-Based Document Search

**User Story:** As the Response_Generator, I want to search documents through tool calls, so that I can retrieve relevant information dynamically.

#### Acceptance Criteria

1. THE MCP_Agent SHALL expose a document search tool to the Response_Generator
2. WHEN the Response_Generator requests a document search, THE MCP_Agent SHALL invoke the Document_Retriever with the search query
3. THE Document_Retriever SHALL perform semantic similarity search against the ChromaDB vector database
4. THE Document_Retriever SHALL return the top 5 most relevant text chunks with similarity scores above 0.6
5. THE MCP_Agent SHALL format retrieved chunks with source metadata and return them to the Response_Generator
6. IF no chunks have similarity scores above 0.6, THEN THE Document_Retriever SHALL return an empty result set
7. THE MCP_Agent SHALL implement the Model Context Protocol specification for tool registration and invocation

### Requirement 5: Response Generation in Local Dialect

**User Story:** As a Malaysian citizen, I want answers in familiar local language, so that I can understand government information more easily.

#### Acceptance Criteria

1. THE Response_Generator SHALL use the aisingapore/Gemma-SEA-LION-v4-4B-VL model
2. WHEN the MCP_Agent provides retrieved document chunks, THE Response_Generator SHALL synthesize an answer based on the retrieved information
3. THE Response_Generator SHALL generate the Simplified_Response using Local_Dialect expressions
4. THE Response_Generator SHALL limit responses to 150 words maximum
5. THE Response_Generator SHALL avoid formal government terminology in favor of colloquial equivalents
6. IF the retrieved information is insufficient to answer the Voice_Query, THEN THE Response_Generator SHALL state that the information is not available in the documents
7. THE Response_Generator SHALL cite the source Government_Document name in the response

### Requirement 6: Audio Response Delivery

**User Story:** As a user with visual impairments, I want to hear the answer spoken aloud, so that I can access information without reading.

#### Acceptance Criteria

1. WHEN the Response_Generator produces a Simplified_Response, THE Inclusive_Citizen_System SHALL convert the text to speech
2. THE Inclusive_Citizen_System SHALL play the audio response through the system's audio output
3. THE Inclusive_Citizen_System SHALL support Bahasa Malaysia and English text-to-speech voices
4. THE Inclusive_Citizen_System SHALL allow users to interrupt the audio response by saying "Halo Citizen" again
5. WHEN audio playback completes, THE Inclusive_Citizen_System SHALL return to listening for the wake-word

### Requirement 7: Error Handling and Fallback

**User Story:** As a user, I want clear feedback when something goes wrong, so that I know what to do next.

#### Acceptance Criteria

1. IF the Voice_Query_Processor fails to transcribe audio, THEN THE Inclusive_Citizen_System SHALL play an error message asking the user to repeat
2. IF the Document_Retriever returns no results, THEN THE Response_Generator SHALL inform the user that no relevant information was found
3. IF the Response_Generator fails to generate a response within 10 seconds, THEN THE Inclusive_Citizen_System SHALL play a timeout message
4. IF the MCP_Agent cannot connect to the Document_Retriever, THEN THE Inclusive_Citizen_System SHALL log the error and inform the user of a technical issue
5. WHEN any component encounters an error, THE Inclusive_Citizen_System SHALL log the error details with timestamp and component name

### Requirement 8: System Configuration and Initialization

**User Story:** As a system administrator, I want to configure the system components, so that the system operates correctly in the deployment environment.

#### Acceptance Criteria

1. THE Inclusive_Citizen_System SHALL load configuration from a settings file at startup
2. THE Inclusive_Citizen_System SHALL validate that the Picovoice Porcupine access key is present
3. THE Inclusive_Citizen_System SHALL verify that the ChromaDB database path is accessible
4. THE Inclusive_Citizen_System SHALL confirm that the Gemma-SEA-LION-v4-4B-VL model is loaded successfully
5. IF any component fails initialization, THEN THE Inclusive_Citizen_System SHALL log the failure and exit with a non-zero status code
6. THE Inclusive_Citizen_System SHALL display initialization status for each component during startup

### Requirement 9: Privacy and Data Security

**User Story:** As a user, I want my voice queries to remain private, so that my personal information is protected.

#### Acceptance Criteria

1. THE Inclusive_Citizen_System SHALL process all voice queries locally without sending data to external servers
2. THE Inclusive_Citizen_System SHALL not store recorded audio after transcription is complete
3. THE Inclusive_Citizen_System SHALL not log the content of Voice_Queries in plain text
4. THE Document_Retriever SHALL only access Government_Documents from the configured local directory
5. THE Inclusive_Citizen_System SHALL run all AI models locally using the Python environment

### Requirement 10: Performance and Responsiveness

**User Story:** As a user, I want quick responses to my questions, so that the interaction feels natural and efficient.

#### Acceptance Criteria

1. WHEN a Voice_Query is transcribed, THE Document_Retriever SHALL return search results within 2 seconds
2. WHEN search results are available, THE Response_Generator SHALL produce a Simplified_Response within 5 seconds
3. THE Inclusive_Citizen_System SHALL provide end-to-end response (from wake-word to audio playback start) within 10 seconds for 90% of queries
4. THE Wake_Word_Detector SHALL consume less than 5% CPU during idle listening
5. THE Inclusive_Citizen_System SHALL operate with a maximum memory footprint of 4GB RAM
