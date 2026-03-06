# Setup Guide - The Inclusive Citizen

This guide walks you through setting up The Inclusive Citizen voice-activated accessibility system.

## Quick Start

1. **Verify Setup**
   ```bash
   python verify_setup.py
   ```
   This will check that all directories and files are in place.

2. **Create Virtual Environment**
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure the System**
   - Open `config/settings.yaml`
   - Replace `YOUR_PORCUPINE_ACCESS_KEY_HERE` with your actual Picovoice access key
   - Get your key from: https://console.picovoice.ai/
   - Adjust other settings as needed

5. **Add Government Documents**
   - Place PDF files in `data/documents/` directory
   - These will be indexed for semantic search

## Project Structure

```
inclusive-citizen/
├── src/                          # Source code modules
│   ├── wake_word_detector.py    # "Halo Citizen" detection
│   ├── voice_query_processor.py # Voice capture & transcription
│   ├── document_retriever.py    # ChromaDB semantic search
│   ├── mcp_agent.py             # Model Context Protocol agent
│   ├── response_generator.py    # LLM response generation
│   ├── tts_engine.py            # Text-to-speech
│   └── system_orchestrator.py   # Main coordinator
├── tests/                        # Test suite
├── config/                       # Configuration
│   └── settings.yaml            # System settings
├── data/
│   ├── documents/               # PDF documents (add here)
│   └── chroma_db/               # Vector database storage
└── requirements.txt              # Python dependencies
```

## Configuration Reference

### Required Settings

**Porcupine Access Key** (Required)
- Get from: https://console.picovoice.ai/
- Used for wake-word detection
- Free tier available

**ChromaDB Path**
- Default: `./data/chroma_db`
- Vector database storage location

**Documents Directory**
- Default: `./data/documents`
- Place government PDF files here

**Model Names**
- Embedding: `sentence-transformers/all-MiniLM-L6-v2`
- LLM: `aisingapore/Gemma-SEA-LION-v4-4B-VL`
- Whisper: `base` (options: tiny, base, small, medium, large)

### Optional Settings

**Performance Tuning**
- `porcupine.sensitivity`: 0.0 to 1.0 (default: 0.5)
- `voice.max_recording_duration`: seconds (default: 30)
- `voice.pause_threshold`: seconds (default: 2.0)
- `retrieval.top_k`: number of chunks (default: 5)

**Language Settings**
- `tts.language`: "ms-MY" (Bahasa Malaysia) or "en-US" (English)
- `tts.rate`: words per minute (default: 150)

**Privacy Settings**
- `logging.log_queries`: false (recommended for privacy)
- All processing is local by default

## Dependencies

### Core Dependencies

- **pvporcupine**: Wake-word detection
- **openai-whisper**: Voice transcription
- **chromadb**: Vector database
- **sentence-transformers**: Text embeddings
- **transformers**: Language models
- **torch**: Deep learning framework
- **pyttsx3**: Text-to-speech
- **pypdf2**: PDF processing

### Testing Dependencies

- **hypothesis**: Property-based testing
- **pytest**: Unit testing framework

## System Requirements

- **Python**: 3.9 or higher
- **RAM**: 4GB minimum (for local model inference)
- **Storage**: 2GB+ for models and documents
- **Microphone**: Required for voice input
- **Speakers**: Required for audio output

## Troubleshooting

### Import Errors
If you get import errors, ensure you're in the virtual environment:
```bash
# Check if venv is activated (should see (venv) in prompt)
which python  # Should point to venv/bin/python
```

### Porcupine Access Key
If wake-word detection fails:
- Verify your access key in `config/settings.yaml`
- Check key is valid at https://console.picovoice.ai/
- Ensure no extra spaces or quotes around the key

### Model Download Issues
Models will download automatically on first run. If downloads fail:
- Check internet connection
- Ensure sufficient disk space
- Try manually downloading models to `models/` directory

### Audio Device Issues
If microphone/speaker not working:
- Check system audio settings
- Verify device permissions
- Test with other audio applications

## Next Steps

After setup is complete:

1. **Run Tests** (when implemented)
   ```bash
   pytest tests/
   ```

2. **Index Documents** (when implemented)
   ```bash
   python -m src.ingest_documents
   ```

3. **Start System** (when implemented)
   ```bash
   python -m src.main
   ```

## Development

For development and testing:

```bash
# Install in development mode
pip install -e .

# Run verification
python verify_setup.py

# Run tests
pytest tests/ -v

# Run property-based tests
pytest tests/ -k property
```

## Support

For issues or questions:
- Check the README.md for overview
- Review requirements.md for detailed specifications
- Review design.md for architecture details

## Privacy Notice

The Inclusive Citizen processes all data locally:
- No voice data sent to external servers
- Audio not stored after transcription
- Query content not logged in plain text
- All AI models run locally

This ensures your privacy and data security.
