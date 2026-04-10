"""Structured logging for the API routing system."""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

from src.config import settings


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter(
                "%(asctime)s | %(name)-28s | %(levelname)-7s | %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO))
    return logger


def log_routing_trace(logger: logging.Logger, trace: dict[str, Any]) -> None:
    """Log a full routing trace as pretty-printed JSON at DEBUG level."""
    logger.debug("ROUTING TRACE\n%s", json.dumps(trace, indent=2, ensure_ascii=False))
