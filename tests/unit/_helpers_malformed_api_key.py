"""A made-up API key, and a search for it that never repeats what it finds.

The key is plain words joined at run time. Every result names the word that was
found by its number, so a failing assertion does not print the key.
"""

from __future__ import annotations

import logging
import sys
import traceback
from contextlib import contextmanager
from typing import Any, Callable, Dict, Iterator, List

from loguru import logger

from src.revenium_mcp_server.log_context import tenant_log_patcher

_WORDS = ("marzipan", "walrus", "teacup", "lantern")

_BROKEN_WITH = {
    "line_feed": "\n",
    "nul": "\0",
    "space": " ",
    "non_ascii_letter": "\N{LATIN SMALL LETTER E WITH ACUTE}",
}

_PADDED = {
    "trailing_space": "{key} ",
    "trailing_line_feed": "{key}\n",
    "leading_space": " {key}",
}

PADDINGS = tuple(_PADDED)


def clean_key() -> str:
    return "_".join(_WORDS)


def padded_key(padding: str) -> str:
    return _PADDED[padding].format(key=clean_key())


def key_broken_by(character_name: str) -> str:
    return "_".join(_WORDS[:2]) + _BROKEN_WITH[character_name] + "_".join(_WORDS[2:])


def short_key() -> str:
    return _WORDS[1]


def leaked_key_parts(text: str) -> List[str]:
    """Which words of the key ``text`` holds, by number."""
    return [f"word {number}" for number, word in enumerate(_WORDS, start=1) if word in text]


def refusal_text(attempt: Callable[[], Any]) -> str:
    """Everything a log of the refusal could print; empty when nothing was refused."""
    try:
        attempt()
    except Exception as error:
        return full_text(error)
    return ""


def full_text(error: BaseException) -> str:
    return "".join(traceback.format_exception(error))


class RecordedLogs:
    """Log records by the place that would show them; its own repr shows no text."""

    def __init__(self) -> None:
        self._texts: Dict[str, List[str]] = {}

    def add(self, place: str, text: str) -> None:
        self._texts.setdefault(place, []).append(text)

    def leaks(self) -> Dict[str, List[str]]:
        """The places that show part of the key, each with the parts it shows."""
        found = {place: leaked_key_parts("\n".join(texts)) for place, texts in self._texts.items()}
        return {place: parts for place, parts in found.items() if parts}

    def add_loguru_record(self, message: Any) -> None:
        record = message.record
        self.add("loguru message", record["message"])
        self.add("loguru extra", "\n".join(f"{name}={value}" for name, value in record["extra"].items()))
        if record["exception"] is not None:
            self.add("loguru exception", full_text(record["exception"].value))


class _RecordingHandler(logging.Handler):
    def __init__(self, logs: RecordedLogs) -> None:
        super().__init__(logging.DEBUG)
        self._logs = logs

    def emit(self, record: logging.LogRecord) -> None:
        self._logs.add(f"{record.name.partition('.')[0]} record", self.format(record))


@contextmanager
def _only_handler(logger_name: str, handler: logging.Handler) -> Iterator[None]:
    standard_logger = logging.getLogger(logger_name)
    handlers, level = standard_logger.handlers, standard_logger.level
    standard_logger.handlers = [handler]
    standard_logger.setLevel(logging.DEBUG)
    try:
        yield
    finally:
        standard_logger.handlers = handlers
        standard_logger.setLevel(level)


@contextmanager
def every_log_recorded() -> Iterator[RecordedLogs]:
    """Record loguru and standard logging at DEBUG, and keep both away from pytest's own report.

    Use it inside the test body: pytest adds its capture handlers to the root
    logger again after the fixtures ran.
    """
    logs = RecordedLogs()
    handler = _RecordingHandler(logs)
    logger.remove()
    logger.add(logs.add_loguru_record, level="DEBUG")
    try:
        with _only_handler("root", handler), _only_handler("httpcore", handler):
            yield logs
    finally:
        logger.remove()
        logger.add(sys.stderr, level="WARNING")
        logger.configure(patcher=tenant_log_patcher)
