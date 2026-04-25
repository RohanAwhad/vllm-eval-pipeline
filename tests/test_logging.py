"""Tests for logging configuration module."""
from __future__ import annotations

import structlog

from src.logging import configure_logging, get_logger


def test_configure_logging_console_output() -> None:
    """Test configure_logging with console output."""
    configure_logging(json_output=False)

    # Verify structlog is configured
    config = structlog.get_config()
    assert config is not None
    assert len(config["processors"]) > 0

    # Verify console renderer is last
    last_processor = config["processors"][-1]
    assert isinstance(last_processor, structlog.dev.ConsoleRenderer)


def test_configure_logging_json_output() -> None:
    """Test configure_logging with JSON output."""
    configure_logging(json_output=True)

    # Verify structlog is configured
    config = structlog.get_config()
    assert config is not None
    assert len(config["processors"]) > 0

    # Verify JSON renderer is last
    last_processor = config["processors"][-1]
    assert isinstance(last_processor, structlog.processors.JSONRenderer)


def test_get_logger() -> None:
    """Test get_logger returns a valid logger."""
    configure_logging(json_output=False)

    logger = get_logger("test_module")
    assert logger is not None

    # Verify it's a structlog logger with common methods
    assert hasattr(logger, "info")
    assert hasattr(logger, "error")
    assert hasattr(logger, "warning")
    assert hasattr(logger, "debug")
    assert hasattr(logger, "bind")


def test_get_logger_with_different_names() -> None:
    """Test that get_logger works with different module names."""
    configure_logging(json_output=False)

    logger1 = get_logger("module1")
    logger2 = get_logger("module2")

    assert logger1 is not None
    assert logger2 is not None

    # Both should be valid loggers
    assert hasattr(logger1, "info")
    assert hasattr(logger2, "info")
