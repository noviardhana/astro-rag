"""Logging configuration shared by the CLI, the Streamlit app and the API.

Library modules only call `logging.getLogger(__name__)`; this module attaches one stream handler to
the `astro_rag` logger. The format is the bare message, so console output looks the same as before
(the messages already carry their own emoji). Set `LOG_LEVEL` (DEBUG, INFO, WARNING, ...) to change the
verbosity; the default is INFO.
"""
from __future__ import annotations

import logging
import os
import sys

LOGGER_NAME = "astro_rag"
_FORMAT = "%(message)s"


def setup_logging(level: int | str | None = None, stream=None) -> logging.Logger:
    """Configure the `astro_rag` logger once (safe to call repeatedly) and return it."""
    logger = logging.getLogger(LOGGER_NAME)
    level = level or os.getenv("LOG_LEVEL", "INFO")
    logger.setLevel(level.upper() if isinstance(level, str) else level)
    if not any(getattr(h, "_astro_rag", False) for h in logger.handlers):
        handler = logging.StreamHandler(stream or sys.stdout)
        handler.setFormatter(logging.Formatter(_FORMAT))
        handler._astro_rag = True           # marker so repeated calls do not add duplicate handlers
        logger.addHandler(handler)
        logger.propagate = False
    return logger
