# The Inclusive Citizen

A voice-activated accessibility system for Malaysian citizens to access and understand local government information through natural voice interaction.

## Overview

The Inclusive Citizen uses wake-word detection, voice processing, document retrieval with RAG (Retrieval-Augmented Generation), and text-to-speech to provide an accessible interface for government information. All processing is done locally to ensure privacy and data security.

## Features

- **Wake-word activation**: Hands-free activation using "Halo Citizen"
- **Voice query processing**: Natural language questions in Bahasa Malaysia and English
- **Document search**: Semantic search across government PDF documents using ChromaDB
- **MCP-based agentic AI**: Language model dynamically searches documents via tool calls
- **Local dialect responses**: Simplified answers in Malaysian colloquialisms
- **Text-to-speech**: Audio responses for accessibility
- **Privacy-first**: All processing done locally, no external data transmission

## Project Structure

```
inclusive-citizen/
├── src/                          # Source code
│   ├── __init__.py              # Package initialization
│   ├── wake_word_detector.py   # Picovoice Porcupine wake-word detection
│   ├── voice_query_processor.py # Voice capture and transcription
│   ├── document_retriever.py    # ChromaDB document search
│   ├── mcp_agent.py             # Model Context Protocol agent
│   ├── response_generator.py    # LLM response generation
│   ├── tts_engine.py            # Text-to-speech engine
│   └── system_orchestrator.py   # Main system coordinator
├── tests/                        # Test suite
│   ├── __init__.py
│   └── conftest.py              # Pytest configuration
├── config/                       # Configuration files
│   └── settings.yaml            # System configuration template
├── data/                         # Data storage
│   ├── documents/               # Government PDF documents
│   └── chroma_db/               # ChromaDB vector database
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## System Requirements

### Hardware Requirements

- **CPU**: Multi-core processor (Intel i5 or equivalent recommended)
- **RAM**: Minimum 4GB available memory
- **Storage**: 10GB free disk space (for models and document database)
- **Audio**: Microphone and speakers/headphones
- **GPU**: Optional (CUDA-compatible GPU for faster model inference)

### Software Requirements

- **Operating System**: Linux, macOS, or Windows 10/11
- **Python**: Version 3.9 or higher
- **Picovoice Porcupine Access Key**: Free tier available at https://console.picovoice.ai/

### Network Requirements

- Internet connection required only for initial setup (downloading models)
- All runtime processing is done locally (no internet required during operation)

## Installation

### Step 1: Get Picovoice Access Key

1. Visit https://console.picovoice.ai/
2. Create a free account or sign in
3. Navigate to the "Access Keys" section
4. Copy your access key (you'll need this for configuration)

### Step 2: Clone and Setup Environment

```bash
# Clone the repository
git clone <repository-url>
cd inclusive-citizen

# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Linux/macOS:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### Step 3: Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt

# This will install:
# - pvporcupine (wake-word detection)
# - openai-whisper (voice transcription)
# - chromadb (vector database)
# - sentence-transformers (embeddings)
# - transformers, torch (language models)
# - pyttsx3 (text-to-speech)
# - pypdf2 (PDF processing)
# - pytest, hypothesis (testing)
```

**Note**: First-time installation will download AI models (approximately 2-3GB). This may take several minutes depending on your internet connection.

### Step 4: Configure the System

Edit `config/settings.yaml` and update the following required fields:

```yaml
porcupine:
  access_key: "YOUR_ACCESS_KEY_HERE"  # Replace with your Picovoice access key
```

All other settings have sensible defaults, but you can customize them as needed.

### Step 5: Create Required Directories

```bash
# Create data directories
mkdir -p data/documents
mkdir -p data/chroma_db
mkdir -p logs
```

### Step 6: Add Government Documents

Place your government PDF documents in the `data/documents/` directory:

```bash
# Example: Copy PDF files
cp /path/to/your/pdfs/*.pdf data/documents/
```

The system will automatically index these documents on first run.

## Configuration

The `config/settings.yaml` file contains all system settings. Here's a detailed explanation of each section:

### Porcupine (Wake-Word Detection)

```yaml
porcupine:
  access_key: "YOUR_ACCESS_KEY_HERE"  # REQUIRED: Your Picovoice access key
  sensitivity: 0.5                     # Range: 0.0-1.0 (higher = more sensitive)
  noise_threshold_db: 80               # Adjust sensitivity above this noise level
```

- **access_key**: Get from https://console.picovoice.ai/ (required)
- **sensitivity**: Lower values reduce false positives, higher values improve detection
- **noise_threshold_db**: Automatically adjusts sensitivity in noisy environments

### ChromaDB (Vector Database)

```yaml
chromadb:
  path: "./data/chroma_db"                    # Database storage location
  collection_name: "government_documents"     # Collection name for embeddings
```

- **path**: Directory where document embeddings are stored
- **collection_name**: Name of the ChromaDB collection

### Documents (PDF Processing)

```yaml
documents:
  directory: "./data/documents"  # Location of government PDF files
  chunk_size: 512                # Tokens per text chunk
  chunk_overlap: 50              # Overlap between chunks for context
```

- **directory**: Place your PDF files here
- **chunk_size**: Larger chunks provide more context but slower search
- **chunk_overlap**: Ensures important information isn't split across chunks

### Embedding Model

```yaml
embedding:
  model_name: "sentence-transformers/all-MiniLM-L6-v2"  # Embedding model
  device: "cpu"                                          # "cpu" or "cuda"
```

- **model_name**: Model for semantic search (default is fast and accurate)
- **device**: Use "cuda" if you have a compatible GPU for faster processing

### Language Model

```yaml
language_model:
  model_name: "aisingapore/Gemma-SEA-LION-v4-4B-VL"  # Response generation model
  device: "cpu"                                       # "cpu" or "cuda"
  max_response_words: 150                             # Maximum response length
  temperature: 0.7                                    # Creativity (0.0-1.0)
```

- **model_name**: Gemma-SEA-LION is optimized for Southeast Asian languages
- **device**: Use "cuda" for GPU acceleration (recommended for faster responses)
- **max_response_words**: Keeps responses concise and accessible
- **temperature**: Higher values = more creative, lower = more factual

### Voice Processing

```yaml
voice:
  transcription_model: "base"     # Whisper model: tiny, base, small, medium, large
  max_recording_duration: 30      # Maximum seconds to record
  pause_threshold: 2.0            # Seconds of silence to end recording
  confidence_threshold: 0.7       # Minimum transcription confidence
```

- **transcription_model**: Larger models are more accurate but slower
- **max_recording_duration**: Prevents indefinite recording
- **pause_threshold**: Adjust if queries are being cut off too early
- **confidence_threshold**: Lower values accept less certain transcriptions

### Text-to-Speech

```yaml
tts:
  language: "ms-MY"  # "ms-MY" for Bahasa Malaysia, "en-US" for English
  rate: 150          # Speech rate (words per minute)
  volume: 0.9        # Volume level (0.0-1.0)
```

- **language**: Set to match your primary language
- **rate**: Adjust for comfortable listening speed
- **volume**: System audio volume level

### Document Retrieval

```yaml
retrieval:
  top_k: 5                # Number of document chunks to retrieve
  min_similarity: 0.6     # Minimum similarity score threshold
  search_timeout: 2.0     # Maximum search time in seconds
```

- **top_k**: More chunks provide more context but slower processing
- **min_similarity**: Higher values return only highly relevant results
- **search_timeout**: Prevents slow searches from blocking the system

### Performance

```yaml
performance:
  response_timeout: 10.0    # Maximum end-to-end response time
  max_memory_gb: 4          # Maximum memory footprint
  max_cpu_percent: 5        # Maximum CPU during idle listening
```

- **response_timeout**: Total time from query to audio response
- **max_memory_gb**: System will warn if memory usage exceeds this
- **max_cpu_percent**: Target CPU usage while listening for wake-word

### Logging

```yaml
logging:
  level: "INFO"                                  # DEBUG, INFO, WARNING, ERROR, CRITICAL
  log_file: "./logs/inclusive_citizen.log"       # Log file location
  log_queries: false                             # Privacy: don't log query text
```

- **level**: Use "DEBUG" for troubleshooting, "INFO" for normal operation
- **log_file**: All system events are logged here
- **log_queries**: Keep false to protect user privacy

### Error Handling

```yaml
error_handling:
  max_retries: 3              # Retry attempts for recoverable errors
  retry_delay: 1.0            # Seconds between retries
  enable_audio_feedback: true # Speak error messages
```

- **max_retries**: Number of retry attempts before giving up
- **retry_delay**: Wait time between retry attempts
- **enable_audio_feedback**: Provides audio feedback for errors

## Adding Government Documents

### Supported Formats

- PDF files with extractable text (not scanned images)
- Documents should be in Bahasa Malaysia or English
- File size: Up to 100MB per document

### Adding Documents

1. Place PDF files in the `data/documents/` directory:

```bash
cp /path/to/document.pdf data/documents/
```

2. The system will automatically detect and index new documents on startup

3. To manually trigger re-indexing, restart the system:

```bash
# Stop the system (Ctrl+C)
# Start again
python -m src.main
```

### Document Organization

You can organize documents in subdirectories:

```
data/documents/
├── local_council/
│   ├── bylaws.pdf
│   └── regulations.pdf
├── health/
│   ├── clinic_info.pdf
│   └── vaccination.pdf
└── utilities/
    ├── water_services.pdf
    └── electricity.pdf
```

The system will recursively search all subdirectories.

### Updating Documents

When you update a document:

1. Replace the old PDF file with the new version
2. Restart the system to trigger re-indexing
3. The system will detect changes and update the database

## Running the Application

### Basic Usage

Start the system with default configuration:

```bash
python -m src.main
```

You should see:

```
======================================================================
THE INCLUSIVE CITIZEN - Voice-Activated Accessibility System
======================================================================
Configuration file: config/settings.yaml
Loading configuration...
✓ Wake-Word Detector initialized
✓ Voice Query Processor initialized
✓ Document Retriever initialized (5 documents indexed)
✓ MCP Agent initialized
✓ Response Generator initialized
✓ Text-to-Speech Engine initialized
✓ All processing verified as local (privacy compliant)
Starting system...
System is running. Press Ctrl+C to stop.
Say 'Halo Citizen' to activate voice interaction.
----------------------------------------------------------------------
```

### Using a Custom Configuration

Specify a different configuration file:

```bash
python -m src.main --config /path/to/custom_config.yaml
```

### Adjusting Log Level

Enable debug logging for troubleshooting:

```bash
python -m src.main --log-level DEBUG
```

Available log levels: DEBUG, INFO, WARNING, ERROR, CRITICAL

### Specifying Log File

Override the log file location:

```bash
python -m src.main --log-file /path/to/custom.log
```

### Combining Options

```bash
python -m src.main --config custom.yaml --log-level DEBUG --log-file debug.log
```

### Interacting with the System

1. **Activate**: Say "Halo Citizen" clearly
2. **Wait for beep**: System confirms it's listening
3. **Ask your question**: Speak naturally in Bahasa Malaysia or English
4. **Listen to response**: System will search documents and speak the answer
5. **Interrupt**: Say "Halo Citizen" again to interrupt and ask a new question

### Example Interaction

```
User: "Halo Citizen"
System: [beep sound]
User: "Bila tarikh akhir bayar cukai pintu?"
System: "Berdasarkan dokumen Majlis Perbandaran, tarikh akhir bayar cukai 
         pintu adalah 28 Februari setiap tahun. Kalau bayar lewat, ada 
         denda tambahan 10%. Sumber: Panduan_Cukai_Pintu_2024.pdf"
```

### Stopping the System

Press `Ctrl+C` to gracefully shutdown:

```
^C
Received SIGINT signal - initiating graceful shutdown...
✓ Wake-Word Detector stopped
✓ Voice Query Processor stopped
✓ Document Retriever stopped
✓ System shutdown completed successfully
```

## Troubleshooting

### Common Issues and Solutions

#### 1. "Configuration file not found"

**Problem**: System can't find `config/settings.yaml`

**Solution**:
```bash
# Verify file exists
ls config/settings.yaml

# If missing, copy from template
cp config/settings.yaml.template config/settings.yaml
```

#### 2. "Invalid Porcupine access key"

**Problem**: Wake-word detection fails to initialize

**Solution**:
- Verify your access key at https://console.picovoice.ai/
- Ensure the key is correctly copied to `config/settings.yaml`
- Check for extra spaces or quotes around the key

#### 3. "Microphone not found" or "Audio input error"

**Problem**: System can't access microphone

**Solution**:
```bash
# Linux: Check microphone permissions
sudo usermod -a -G audio $USER

# macOS: Grant microphone permission in System Preferences > Security & Privacy

# Windows: Check microphone privacy settings
# Settings > Privacy > Microphone > Allow apps to access microphone
```

#### 4. "ChromaDB connection failed"

**Problem**: Vector database can't be accessed

**Solution**:
```bash
# Ensure directory exists and is writable
mkdir -p data/chroma_db
chmod 755 data/chroma_db

# If corrupted, delete and restart
rm -rf data/chroma_db
python -m src.main
```

#### 5. "Model download failed" or "Out of memory"

**Problem**: AI models can't be loaded

**Solution**:
- Ensure you have at least 4GB free RAM
- Use smaller models in `config/settings.yaml`:
  ```yaml
  voice:
    transcription_model: "tiny"  # Instead of "base"
  ```
- Close other applications to free memory

#### 6. "No documents found" or "Search returns no results"

**Problem**: Document retrieval isn't working

**Solution**:
```bash
# Verify documents exist
ls data/documents/

# Check PDF files are readable
file data/documents/*.pdf

# Restart to trigger indexing
python -m src.main
```

#### 7. "Wake-word not detected" or "Too many false positives"

**Problem**: Wake-word detection is too sensitive or not sensitive enough

**Solution**:
- Adjust sensitivity in `config/settings.yaml`:
  ```yaml
  porcupine:
    sensitivity: 0.7  # Increase for better detection
    # or
    sensitivity: 0.3  # Decrease to reduce false positives
  ```
- Ensure microphone is positioned correctly
- Reduce background noise

#### 8. "Transcription confidence too low"

**Problem**: Voice queries aren't being understood

**Solution**:
- Speak more clearly and slowly
- Reduce background noise
- Lower confidence threshold:
  ```yaml
  voice:
    confidence_threshold: 0.5  # Lower from 0.7
  ```
- Use a better microphone

#### 9. "Response timeout" or "System is slow"

**Problem**: Responses take too long

**Solution**:
- Use GPU acceleration if available:
  ```yaml
  embedding:
    device: "cuda"
  language_model:
    device: "cuda"
  ```
- Use smaller models:
  ```yaml
  voice:
    transcription_model: "tiny"
  ```
- Reduce document chunk retrieval:
  ```yaml
  retrieval:
    top_k: 3  # Reduce from 5
  ```

#### 10. "Text-to-speech not working"

**Problem**: No audio output

**Solution**:
```bash
# Linux: Install espeak
sudo apt-get install espeak

# macOS: Should work out of the box
# Check System Preferences > Sound > Output

# Windows: Ensure audio drivers are installed
# Check Sound settings > Output device
```

### Getting Help

If you encounter issues not covered here:

1. Check the logs:
   ```bash
   tail -f logs/inclusive_citizen.log
   ```

2. Run with debug logging:
   ```bash
   python -m src.main --log-level DEBUG
   ```

3. Verify system requirements:
   ```bash
   python --version  # Should be 3.9+
   pip list | grep -E "pvporcupine|whisper|chromadb"
   ```

4. Check component status during startup for specific initialization failures

### Performance Optimization

#### For Low-End Systems

```yaml
# Use smaller, faster models
voice:
  transcription_model: "tiny"

embedding:
  model_name: "sentence-transformers/all-MiniLM-L6-v2"
  device: "cpu"

language_model:
  device: "cpu"

retrieval:
  top_k: 3
```

#### For High-End Systems with GPU

```yaml
# Use larger, more accurate models
voice:
  transcription_model: "medium"

embedding:
  device: "cuda"

language_model:
  device: "cuda"

retrieval:
  top_k: 5
```

## Usage Examples

### Example 1: Asking About Local Services

```
User: "Halo Citizen"
System: [beep]
User: "Di mana klinik kesihatan yang paling dekat?"
System: "Klinik Kesihatan Taman Melati terletak di Jalan Melati 3/2. 
         Buka Isnin hingga Jumaat, 8 pagi sampai 5 petang. Sabtu tutup. 
         Nombor telefon 03-4567-8900. Sumber: Panduan_Kesihatan_2024.pdf"
```

### Example 2: Inquiring About Regulations

```
User: "Halo Citizen"
System: [beep]
User: "What are the requirements for business license?"
System: "For business license, you need IC copy, business address proof, 
         and RM50 fee. Submit at Majlis counter, ground floor. Processing 
         takes 14 working days. Source: Business_License_Guide.pdf"
```

### Example 3: Checking Payment Deadlines

```
User: "Halo Citizen"
System: [beep]
User: "Bila kena bayar bil air?"
System: "Bil air kena bayar sebelum hari ke-15 setiap bulan. Kalau lewat, 
         ada caj tambahan RM5. Boleh bayar online atau di kaunter Syarikat 
         Air. Sumber: Panduan_Utiliti_2024.pdf"
```

### Example 4: Handling Unknown Information

```
User: "Halo Citizen"
System: [beep]
User: "Berapa harga rumah di kawasan ini?"
System: "Maaf, maklumat tentang harga rumah tidak ada dalam dokumen 
         kerajaan yang saya ada. Sila hubungi pejabat tanah atau ejen 
         hartanah untuk maklumat ini."
```

### Example 5: Interrupting a Response

```
User: "Halo Citizen"
System: [beep]
User: "Tell me about parking regulations"
System: "Parking regulations state that you must display a valid parking 
         coupon during business hours from 8am to 6pm on weekdays. The 
         parking rate is RM1 per hour and—"
User: "Halo Citizen"  [interrupts]
System: [stops speaking, beep]
User: "What about weekend parking?"
System: "Weekend parking is free on Saturdays and Sundays. No parking 
         coupon needed. Source: Parking_Regulations_2024.pdf"
```

## Technology Stack

- **Wake-word Detection**: Picovoice Porcupine
- **Voice Transcription**: OpenAI Whisper
- **Vector Database**: ChromaDB
- **Embeddings**: sentence-transformers
- **Language Model**: aisingapore/Gemma-SEA-LION-v4-4B-VL
- **MCP Framework**: Python MCP SDK
- **Text-to-Speech**: pyttsx3
- **PDF Processing**: PyPDF2
- **Testing**: pytest, Hypothesis

## Testing

Run the test suite:

```bash
pytest tests/
```

Run property-based tests:

```bash
pytest tests/ -k property
```

## Development

This project follows the requirements and design specifications in `.kiro/specs/inclusive-citizen/`.

### Requirements

See `requirements.md` for detailed functional requirements and acceptance criteria.

### Design

See `design.md` for architecture, component interfaces, and correctness properties.

### Tasks

See `tasks.md` for implementation task breakdown.

## Privacy and Security

- All voice processing is done locally
- No data is sent to external servers
- Audio recordings are not persisted after transcription
- Query content is not logged in plain text
- All AI models run locally

## License

(To be determined)

## Contributors

The Inclusive Citizen Team
