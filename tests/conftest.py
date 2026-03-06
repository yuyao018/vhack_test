"""
Pytest configuration and shared fixtures for test suite.
"""

import pytest
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock
import numpy as np


# Mock chromadb before any imports to avoid Python 3.13 compatibility issues
# ChromaDB has type checking issues with MagicMock in Python 3.13
def create_chromadb_mock():
    """Create a properly configured chromadb mock."""
    mock_chromadb = MagicMock()
    
    # Mock the Settings class
    mock_settings = Mock()
    mock_chromadb.config = Mock()
    mock_chromadb.config.Settings = mock_settings
    
    # Mock the collection
    mock_collection = Mock()
    mock_collection.add = Mock()
    mock_collection.query = Mock(return_value={'ids': [[]], 'documents': [[]], 'metadatas': [[]], 'distances': [[]]})
    mock_collection.count = Mock(return_value=0)
    mock_collection.get = Mock(return_value={'ids': []})
    mock_collection.delete = Mock()
    
    # Mock the client
    mock_client = Mock()
    mock_client.get_or_create_collection = Mock(return_value=mock_collection)
    
    # Mock PersistentClient
    mock_chromadb.PersistentClient = Mock(return_value=mock_client)
    
    return mock_chromadb


def create_sentence_transformers_mock():
    """Create a properly configured sentence_transformers mock."""
    mock_st = MagicMock()
    
    # Mock the SentenceTransformer class
    mock_model = Mock()
    # Mock encode to return numpy arrays
    mock_model.encode = Mock(side_effect=lambda texts: np.random.rand(len(texts) if isinstance(texts, list) else 1, 384))
    
    mock_st.SentenceTransformer = Mock(return_value=mock_model)
    
    return mock_st


# Only mock chromadb if it's not already imported
if 'chromadb' not in sys.modules:
    sys.modules['chromadb'] = create_chromadb_mock()
    sys.modules['chromadb.config'] = create_chromadb_mock().config

# Mock sentence_transformers to avoid model loading issues
if 'sentence_transformers' not in sys.modules:
    sys.modules['sentence_transformers'] = create_sentence_transformers_mock()


@pytest.fixture
def test_data_dir():
    """Return path to test data directory."""
    return Path(__file__).parent / "test_data"


@pytest.fixture
def sample_config():
    """Return sample system configuration for testing."""
    from src.system_orchestrator import SystemConfig
    
    return SystemConfig(
        porcupine_access_key="test_key",
        chroma_db_path="./test_data/chroma_db",
        model_name="test_model",
        documents_directory="./test_data/documents",
        tts_language="ms-MY",
        log_level="DEBUG"
    )



