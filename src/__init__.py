"""
The Inclusive Citizen - Voice-Activated Accessibility System

A voice-activated accessibility system for Malaysian citizens to access
and understand local government information through natural voice interaction.

The system uses:
- Wake-word detection (Picovoice Porcupine)
- Voice transcription (Whisper)
- Document retrieval with RAG (ChromaDB)
- Response generation (Gemma-SEA-LION-v4-4B-VL)
- Text-to-speech delivery (pyttsx3)

All processing is done locally to ensure privacy and data security.
"""

__version__ = "0.1.0"
__author__ = "The Inclusive Citizen Team"

# Package metadata
__all__ = [
    "__version__",
    "__author__",
]
