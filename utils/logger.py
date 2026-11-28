"""Structured logging setup for FootballVision AI."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str = "footballvision",
    level: str = "INFO",
    log_dir: Optional[str] = "outputs/logs",
) -> logging.Logger:
    """Configure and return an application logger.

    Args:
        name: Logger name.
        level: Logging level string (DEBUG, INFO, WARNING, ERROR).
        log_dir: Optional directory for rotating file logs.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    if log_dir:
        try:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(
                os.path.join(log_dir, "footballvision.log"),
                encoding="utf-8",
            )
            file_handler.setLevel(numeric_level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except OSError:
            pass

    logger.propagate = False
    return logger


def get_logger(module_name: str) -> logging.Logger:
    """Return a child logger under the main footballvision namespace."""
    root = setup_logger()
    if module_name.startswith("footballvision"):
        return logging.getLogger(module_name)
    return root.getChild(module_name)
