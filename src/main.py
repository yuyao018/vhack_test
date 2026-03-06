#!/usr/bin/env python3
"""
Main Entry Point for The Inclusive Citizen System

This module provides the command-line interface and main execution loop
for the voice-activated accessibility system. It handles configuration loading,
signal handling for graceful shutdown, and system lifecycle management.

Validates: Requirements 8.1, 8.5
"""

import sys
import signal
import logging
import argparse
from pathlib import Path
from typing import Optional

from src.system_orchestrator import InclusiveCitizenSystem


# Global reference to system instance for signal handlers
_system_instance: Optional[InclusiveCitizenSystem] = None


def setup_logging(log_level: str = "INFO", log_file: Optional[str] = None) -> None:
    """
    Configure logging with appropriate format and level.
    
    Sets up console and optional file logging with timestamps,
    component names, and log levels.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional path to log file
        
    Validates: Requirement 8.1
    """
    # Convert log level string to logging constant
    numeric_level = getattr(logging, log_level.upper(), logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)
    
    # Remove existing handlers
    root_logger.handlers.clear()
    
    # Add console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    
    # Add file handler if log file specified
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)


def signal_handler(signum: int, frame) -> None:
    """
    Handle SIGINT and SIGTERM signals for graceful shutdown.
    
    Stops the system gracefully when receiving interrupt signals,
    ensuring all components are properly cleaned up.
    
    Args:
        signum: Signal number
        frame: Current stack frame
        
    Validates: Requirement 8.1
    """
    global _system_instance
    
    logger = logging.getLogger(__name__)
    signal_name = signal.Signals(signum).name
    
    logger.info(f"\nReceived {signal_name} signal - initiating graceful shutdown...")
    
    if _system_instance:
        try:
            _system_instance.stop()
            logger.info("System shutdown completed successfully")
            sys.exit(0)
        except Exception as e:
            logger.error(f"Error during shutdown: {e}")
            sys.exit(1)
    else:
        logger.warning("No system instance to shutdown")
        sys.exit(0)


def parse_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments.
    
    Supports configuration file path specification with sensible defaults.
    
    Returns:
        Parsed command-line arguments
        
    Validates: Requirement 8.1
    """
    parser = argparse.ArgumentParser(
        description="The Inclusive Citizen - Voice-Activated Accessibility System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                              # Use default config
  %(prog)s --config custom.yaml         # Use custom config
  %(prog)s --log-level DEBUG            # Enable debug logging
        """
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config/settings.yaml',
        help='Path to configuration file (default: config/settings.yaml)'
    )
    
    parser.add_argument(
        '--log-level',
        type=str,
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'],
        help='Override logging level from config file'
    )
    
    parser.add_argument(
        '--log-file',
        type=str,
        help='Override log file path from config file'
    )
    
    parser.add_argument(
        '--version',
        action='version',
        version='The Inclusive Citizen v1.0.0'
    )
    
    return parser.parse_args()


def main() -> int:
    """
    Main entry point for The Inclusive Citizen System.
    
    Handles:
    - Command-line argument parsing
    - Configuration loading
    - Logging setup
    - Signal handler registration
    - System initialization and startup
    - Main execution loop
    - Error handling and exit codes
    
    Returns:
        Exit code (0 for success, non-zero for failure)
        
    Exit Codes:
        0: Successful execution
        1: General error
        2: Configuration file not found
        3: Configuration validation error
        4: Component initialization failure
        5: Runtime error
        
    Validates: Requirements 8.1, 8.5
    """
    global _system_instance
    
    # Parse command-line arguments
    args = parse_arguments()
    
    # Setup initial logging (will be reconfigured after loading config)
    setup_logging(
        log_level=args.log_level or 'INFO',
        log_file=args.log_file
    )
    
    logger = logging.getLogger(__name__)
    
    try:
        # Display startup banner
        logger.info("=" * 70)
        logger.info("THE INCLUSIVE CITIZEN - Voice-Activated Accessibility System")
        logger.info("=" * 70)
        logger.info(f"Configuration file: {args.config}")
        
        # Verify configuration file exists
        config_path = Path(args.config)
        if not config_path.exists():
            logger.error(f"Configuration file not found: {args.config}")
            logger.error("Please create a configuration file or specify a valid path")
            return 2  # Exit code 2: Configuration file not found
        
        # Load configuration and initialize system
        logger.info("Loading configuration...")
        
        try:
            _system_instance = InclusiveCitizenSystem.from_config_file(args.config)
        except FileNotFoundError as e:
            logger.error(f"Configuration file error: {e}")
            return 2  # Exit code 2: Configuration file not found
        except ValueError as e:
            logger.error(f"Configuration validation error: {e}")
            return 3  # Exit code 3: Configuration validation error
        except RuntimeError as e:
            logger.error(f"Component initialization failed: {e}")
            return 4  # Exit code 4: Component initialization failure (Requirement 8.5)
        
        # Reconfigure logging with settings from config file (if not overridden)
        if not args.log_level and not args.log_file:
            setup_logging(
                log_level=_system_instance.config.log_level,
                log_file=None  # File logging handled by config
            )
        
        # Register signal handlers for graceful shutdown
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
        
        logger.info("Signal handlers registered (SIGINT, SIGTERM)")
        
        # Verify local processing (privacy requirement)
        if _system_instance.verify_local_processing():
            logger.info("✓ All processing verified as local (privacy compliant)")
        else:
            logger.warning("⚠ Could not verify all processing is local")
        
        # Start the system
        logger.info("Starting system...")
        _system_instance.start()
        
        # Main loop - keep running until interrupted
        logger.info("System is running. Press Ctrl+C to stop.")
        logger.info("Say 'Halo Citizen' to activate voice interaction.")
        logger.info("-" * 70)
        
        # Keep main thread alive while system runs
        # Note: signal.pause() is not available on Windows, so we use a loop
        try:
            if hasattr(signal, 'pause'):
                signal.pause()  # Unix/Linux: Wait for signals
            else:
                # Windows: Keep thread alive with sleep loop
                import time
                while True:
                    time.sleep(1)
        except KeyboardInterrupt:
            # Handle Ctrl+C gracefully
            logger.info("\nKeyboard interrupt received")
            if _system_instance:
                _system_instance.stop()
        
        # This point is reached only after signal handler exits or KeyboardInterrupt
        return 0
        
    except Exception as e:
        # Catch any unexpected errors
        logger.error(f"Unexpected error: {e}", exc_info=True)
        if _system_instance:
            try:
                _system_instance.stop()
            except Exception as stop_error:
                logger.error(f"Error during emergency shutdown: {stop_error}")
        return 5  # Exit code 5: Runtime error


if __name__ == "__main__":
    sys.exit(main())
