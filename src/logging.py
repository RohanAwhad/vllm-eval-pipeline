"""Structured logging configuration using structlog."""
from __future__ import annotations

from typing import Any

import structlog


def configure_logging(json_output: bool = False) -> None:
    """Configure structlog with appropriate processors.

    Args:
        json_output: If True, use JSONRenderer for structured output.
                    If False, use ConsoleRenderer for human-readable output.
    """
    processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
    ]

    if json_output:
        processors.append(structlog.processors.JSONRenderer())
    else:
        processors.append(structlog.dev.ConsoleRenderer())

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.make_filtering_bound_logger,  # type: ignore[arg-type]
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str) -> Any:
    """Get a bound logger with the given name.

    Args:
        name: Logger name (usually __name__).

    Returns:
        Bound structlog logger.
    """
    return structlog.get_logger(name)
