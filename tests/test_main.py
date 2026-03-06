"""
Unit tests for main.py entry point

Tests command-line argument parsing, logging configuration,
and main function behavior.

Validates: Requirements 8.1, 8.5
"""

import sys
import logging
import tempfile
import pytest
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock, create_autospec
from io import StringIO

# Mock all external dependencies before importing
mock_modules = {
    'pvporcupine': MagicMock(),
    'whisper': MagicMock(),
    'pyaudio': MagicMock(),
    'chromadb': MagicMock(),
    'chromadb.config': MagicMock(),
    'sentence_transformers': MagicMock(),
    'transformers': MagicMock(),
    'torch': MagicMock(),
    'pyttsx3': MagicMock(),
    'PyPDF2': MagicMock(),
}

for module_name, mock_module in mock_modules.items():
    sys.modules[module_name] = mock_module

from src.main import (
    setup_logging,
    parse_arguments,
    main
)


class TestLoggingSetup:
    """Test logging configuration."""
    
    def test_setup_logging_default_level(self):
        """Test logging setup with default INFO level."""
        setup_logging(log_level="INFO")
        
        logger = logging.getLogger()
        assert logger.level == logging.INFO
    
    def test_setup_logging_debug_level(self):
        """Test logging setup with DEBUG level."""
        setup_logging(log_level="DEBUG")
        
        logger = logging.getLogger()
        assert logger.level == logging.DEBUG
    
    def test_setup_logging_with_file(self):
        """Test logging setup with file output."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "test.log"
            setup_logging(log_level="INFO", log_file=str(log_file))
            
            # Log a test message
            logger = logging.getLogger("test")
            logger.info("Test message")
            
            # Close all handlers to release file lock
            for handler in logging.getLogger().handlers[:]:
                handler.close()
                logging.getLogger().removeHandler(handler)
            
            # Verify file was created and contains message
            assert log_file.exists()
            content = log_file.read_text()
            assert "Test message" in content
    
    def test_setup_logging_creates_log_directory(self):
        """Test that logging setup creates log directory if needed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "logs" / "subdir" / "test.log"
            setup_logging(log_level="INFO", log_file=str(log_file))
            
            # Close all handlers to release file lock
            for handler in logging.getLogger().handlers[:]:
                handler.close()
                logging.getLogger().removeHandler(handler)
            
            # Verify directory was created
            assert log_file.parent.exists()


class TestArgumentParsing:
    """Test command-line argument parsing."""
    
    def test_parse_arguments_default_config(self):
        """Test default configuration file path."""
        with patch('sys.argv', ['main.py']):
            args = parse_arguments()
            assert args.config == 'config/settings.yaml'
    
    def test_parse_arguments_custom_config(self):
        """Test custom configuration file path."""
        with patch('sys.argv', ['main.py', '--config', 'custom.yaml']):
            args = parse_arguments()
            assert args.config == 'custom.yaml'
    
    def test_parse_arguments_log_level(self):
        """Test log level override."""
        with patch('sys.argv', ['main.py', '--log-level', 'DEBUG']):
            args = parse_arguments()
            assert args.log_level == 'DEBUG'
    
    def test_parse_arguments_log_file(self):
        """Test log file override."""
        with patch('sys.argv', ['main.py', '--log-file', 'custom.log']):
            args = parse_arguments()
            assert args.log_file == 'custom.log'
    
    def test_parse_arguments_all_options(self):
        """Test parsing all options together."""
        with patch('sys.argv', [
            'main.py',
            '--config', 'test.yaml',
            '--log-level', 'WARNING',
            '--log-file', 'test.log'
        ]):
            args = parse_arguments()
            assert args.config == 'test.yaml'
            assert args.log_level == 'WARNING'
            assert args.log_file == 'test.log'


class TestMainFunction:
    """Test main function behavior."""
    
    def test_main_missing_config_file(self):
        """
        Test that main returns exit code 2 when config file is missing.
        
        Validates: Requirement 8.5
        """
        with patch('sys.argv', ['main.py', '--config', 'nonexistent.yaml']):
            exit_code = main()
            assert exit_code == 2
    
    @patch('src.main.InclusiveCitizenSystem')
    def test_main_configuration_validation_error(self, mock_system_class):
        """
        Test that main returns exit code 3 for configuration validation errors.
        
        Validates: Requirement 8.5
        """
        # Create a temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("invalid: config")
            config_path = f.name
        
        try:
            # Mock system initialization to raise ValueError
            mock_system_class.from_config_file.side_effect = ValueError("Invalid config")
            
            with patch('sys.argv', ['main.py', '--config', config_path]):
                exit_code = main()
                assert exit_code == 3
        finally:
            Path(config_path).unlink()
    
    @patch('src.main.InclusiveCitizenSystem')
    def test_main_component_initialization_failure(self, mock_system_class):
        """
        Test that main returns exit code 4 when component initialization fails.
        
        Validates: Requirement 8.5
        """
        # Create a temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("test: config")
            config_path = f.name
        
        try:
            # Mock system initialization to raise RuntimeError
            mock_system_class.from_config_file.side_effect = RuntimeError("Component failed")
            
            with patch('sys.argv', ['main.py', '--config', config_path]):
                exit_code = main()
                assert exit_code == 4
        finally:
            Path(config_path).unlink()
    
    @patch('time.sleep')  # Mock sleep to avoid actual waiting
    @patch('src.main.InclusiveCitizenSystem')
    def test_main_successful_startup(self, mock_system_class, mock_sleep):
        """
        Test successful system startup and initialization.
        
        Validates: Requirement 8.1
        """
        # Create a temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("test: config")
            config_path = f.name
        
        try:
            # Mock system instance
            mock_system = MagicMock()
            mock_system.config.log_level = "INFO"
            mock_system.verify_local_processing.return_value = True
            mock_system_class.from_config_file.return_value = mock_system
            
            # Mock sleep to raise KeyboardInterrupt after first call
            mock_sleep.side_effect = KeyboardInterrupt()
            
            with patch('sys.argv', ['main.py', '--config', config_path]):
                exit_code = main()
                
                # Verify system was initialized and started
                mock_system_class.from_config_file.assert_called_once_with(config_path)
                mock_system.start.assert_called_once()
                mock_system.stop.assert_called_once()
                
                assert exit_code == 0
        finally:
            Path(config_path).unlink()
    
    @patch('time.sleep')  # Mock sleep to avoid actual waiting
    @patch('src.main.InclusiveCitizenSystem')
    def test_main_handles_keyboard_interrupt(self, mock_system_class, mock_sleep):
        """Test that main handles KeyboardInterrupt gracefully."""
        # Create a temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("test: config")
            config_path = f.name
        
        try:
            # Mock system instance
            mock_system = MagicMock()
            mock_system.config.log_level = "INFO"
            mock_system.verify_local_processing.return_value = True
            mock_system_class.from_config_file.return_value = mock_system
            
            # Simulate KeyboardInterrupt
            mock_sleep.side_effect = KeyboardInterrupt()
            
            with patch('sys.argv', ['main.py', '--config', config_path]):
                exit_code = main()
                
                # Should stop system and return 0
                mock_system.stop.assert_called_once()
                assert exit_code == 0
        finally:
            Path(config_path).unlink()
    
    @patch('time.sleep')  # Mock sleep to avoid actual waiting
    @patch('src.main.InclusiveCitizenSystem')
    def test_main_handles_unexpected_error(self, mock_system_class, mock_sleep):
        """
        Test that main returns exit code 5 for unexpected runtime errors.
        
        Validates: Requirement 8.5
        """
        # Create a temporary config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("test: config")
            config_path = f.name
        
        try:
            # Mock system instance
            mock_system = MagicMock()
            mock_system.config.log_level = "INFO"
            mock_system.verify_local_processing.return_value = True
            mock_system_class.from_config_file.return_value = mock_system
            
            # Simulate unexpected error
            mock_sleep.side_effect = Exception("Unexpected error")
            
            with patch('sys.argv', ['main.py', '--config', config_path]):
                exit_code = main()
                
                # Should attempt to stop system and return 5
                mock_system.stop.assert_called_once()
                assert exit_code == 5
        finally:
            Path(config_path).unlink()


class TestSignalHandling:
    """Test signal handler behavior."""
    
    @patch('src.main._system_instance')
    def test_signal_handler_stops_system(self, mock_system):
        """Test that signal handler stops the system gracefully."""
        from src.main import signal_handler
        import signal as sig
        
        mock_system.stop = Mock()
        
        with pytest.raises(SystemExit) as exc_info:
            signal_handler(sig.SIGINT, None)
        
        mock_system.stop.assert_called_once()
        assert exc_info.value.code == 0
    
    def test_signal_handler_no_system_instance(self):
        """Test signal handler when no system instance exists."""
        from src.main import signal_handler
        import signal as sig
        
        # Clear global system instance
        import src.main
        src.main._system_instance = None
        
        with pytest.raises(SystemExit) as exc_info:
            signal_handler(sig.SIGINT, None)
        
        assert exc_info.value.code == 0
