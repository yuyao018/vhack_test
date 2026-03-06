# The Inclusive Citizen - Usage Guide

## Running the Application

### Basic Usage

To start The Inclusive Citizen system with the default configuration:

```bash
python src/main.py
```

This will:
1. Load configuration from `config/settings.yaml`
2. Initialize all system components
3. Start listening for the wake-word "Halo Citizen"
4. Display initialization status for each component

### Command-Line Options

#### Custom Configuration File

Specify a custom configuration file:

```bash
python src/main.py --config /path/to/custom/settings.yaml
```

#### Override Log Level

Override the logging level from the configuration file:

```bash
python src/main.py --log-level DEBUG
```

Available log levels: `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`

#### Override Log File

Override the log file path:

```bash
python src/main.py --log-file /path/to/custom.log
```

#### Combined Options

You can combine multiple options:

```bash
python src/main.py --config custom.yaml --log-level DEBUG --log-file debug.log
```

#### Version Information

Display version information:

```bash
python src/main.py --version
```

### Stopping the Application

To gracefully stop the application:

- Press `Ctrl+C` (sends SIGINT signal)
- Or send SIGTERM signal: `kill <pid>`

The application will:
1. Stop wake-word detection
2. Interrupt any ongoing speech
3. Clean up all resources
4. Exit with status code 0

## Exit Codes

The application uses the following exit codes:

| Exit Code | Meaning |
|-----------|---------|
| 0 | Successful execution |
| 1 | General error |
| 2 | Configuration file not found |
| 3 | Configuration validation error |
| 4 | Component initialization failure |
| 5 | Runtime error |

## Configuration File

The configuration file (`config/settings.yaml`) must include:

- **Porcupine access key** (required): Get from https://console.picovoice.ai/
- **ChromaDB path** (required): Path to vector database storage
- **Model name** (required): Language model for response generation
- **Documents directory** (required): Path to government PDF documents
- **TTS language** (required): Text-to-speech language code
- **Log level** (required): Logging verbosity level

See `config/settings.yaml` for a complete configuration template.

## System Requirements

### Required Dependencies

Install all dependencies from `requirements.txt`:

```bash
pip install -r requirements.txt
```

### Hardware Requirements

- **CPU**: Multi-core processor (4+ cores recommended)
- **RAM**: Minimum 4GB (8GB recommended)
- **Storage**: 10GB free space for models and documents
- **Audio**: Microphone and speakers/headphones

### Operating System

- **Linux**: Fully supported
- **macOS**: Fully supported
- **Windows**: Supported (uses sleep loop instead of signal.pause())

## Usage Example

### Starting the System

```bash
$ python src/main.py
2026-03-06 12:00:00 - src.main - INFO - ======================================================================
2026-03-06 12:00:00 - src.main - INFO - THE INCLUSIVE CITIZEN - Voice-Activated Accessibility System
2026-03-06 12:00:00 - src.main - INFO - ======================================================================
2026-03-06 12:00:00 - src.main - INFO - Configuration file: config/settings.yaml
2026-03-06 12:00:00 - src.main - INFO - Loading configuration...
2026-03-06 12:00:00 - src.main - INFO - ============================================================
2026-03-06 12:00:00 - src.main - INFO - Initializing The Inclusive Citizen System
2026-03-06 12:00:00 - src.main - INFO - ============================================================
2026-03-06 12:00:01 - src.main - INFO - ✓ Wake-Word Detector initialized (0.45s)
2026-03-06 12:00:02 - src.main - INFO - ✓ Voice Query Processor initialized (1.23s)
2026-03-06 12:00:03 - src.main - INFO - ✓ Document Retriever initialized (0.89s)
2026-03-06 12:00:03 - src.main - INFO - ✓ MCP Agent initialized (0.12s)
2026-03-06 12:00:05 - src.main - INFO - ✓ Response Generator initialized (2.34s)
2026-03-06 12:00:05 - src.main - INFO - ✓ Text-to-Speech Engine initialized (0.23s)
2026-03-06 12:00:05 - src.main - INFO - ============================================================
2026-03-06 12:00:05 - src.main - INFO - System initialization completed successfully
2026-03-06 12:00:05 - src.main - INFO - ============================================================
2026-03-06 12:00:05 - src.main - INFO - Signal handlers registered (SIGINT, SIGTERM)
2026-03-06 12:00:05 - src.main - INFO - ✓ All processing verified as local (privacy compliant)
2026-03-06 12:00:05 - src.main - INFO - Starting system...
2026-03-06 12:00:05 - src.main - INFO - System started - listening for wake-word 'Halo Citizen'
2026-03-06 12:00:05 - src.main - INFO - System is running. Press Ctrl+C to stop.
2026-03-06 12:00:05 - src.main - INFO - Say 'Halo Citizen' to activate voice interaction.
2026-03-06 12:00:05 - src.main - INFO - ----------------------------------------------------------------------
```

### Interacting with the System

1. Say **"Halo Citizen"** to activate the system
2. Wait for the audio confirmation beep
3. Ask your question in natural language
4. Listen to the spoken response
5. The system returns to listening for the wake-word

### Stopping the System

```bash
^C
2026-03-06 12:30:00 - src.main - INFO - 
Received SIGINT signal - initiating graceful shutdown...
2026-03-06 12:30:00 - src.main - INFO - Stopping The Inclusive Citizen System...
2026-03-06 12:30:00 - src.main - INFO - System stopped successfully
2026-03-06 12:30:00 - src.main - INFO - System shutdown completed successfully
```

## Troubleshooting

### Configuration File Not Found

```
ERROR - Configuration file not found: config/settings.yaml
ERROR - Please create a configuration file or specify a valid path
```

**Solution**: Create `config/settings.yaml` or specify a valid config file path with `--config`

### Component Initialization Failure

```
ERROR - Failed to initialize components: Wake-Word Detector
ERROR - Component initialization failed: Porcupine access key is missing
```

**Solution**: Ensure all required configuration values are present and valid

### Permission Errors

```
ERROR - ChromaDB parent directory not accessible: /path/to/chroma_db
```

**Solution**: Ensure the application has read/write permissions for all configured paths

## Privacy and Security

The Inclusive Citizen processes all data locally:

- ✓ Voice queries are processed locally (no external API calls)
- ✓ Audio is not stored after transcription
- ✓ Query content is not logged in plain text (hashed for privacy)
- ✓ All AI models run locally
- ✓ Documents are accessed only from configured local directory

## Support

For issues or questions:
1. Check the logs for detailed error messages
2. Verify configuration file is valid
3. Ensure all dependencies are installed
4. Check system requirements are met
