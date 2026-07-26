"""Logging with secret redaction.

httpx logs every request URL at INFO, and the Telegram API embeds the bot
token in the path - that is how the token ended up in bot.log in plain text.
httpx is silenced and everything else passes through a redaction filter.
"""
import logging
import logging.handlers
import os
from pathlib import Path
from typing import Optional

from .config import settings

REDACTED = '***REDACTED***'
_SECRET_SUFFIXES = ('_TOKEN', '_API_KEY', '_KEY', '_SECRET')


class RedactFilter(logging.Filter):
    """Replaces any environment secret appearing in a log record."""

    def __init__(self, secrets: Optional[list[str]] = None):
        super().__init__()
        self.secrets = secrets if secrets is not None else self._secrets_from_env()

    @staticmethod
    def _secrets_from_env() -> list[str]:
        return [
            value for name, value in os.environ.items()
            if name.endswith(_SECRET_SUFFIXES) and value and len(value) > 8
        ]

    def filter(self, record: logging.LogRecord) -> bool:
        if not self.secrets:
            return True
        message = record.getMessage()
        redacted = message
        for secret in self.secrets:
            if secret in redacted:
                redacted = redacted.replace(secret, REDACTED)
        if redacted != message:
            record.msg, record.args = redacted, ()
        return True


def setup_logging(log_path: Optional[Path] = None, level: int = logging.INFO) -> None:
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    redact = RedactFilter()

    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    stream.addFilter(redact)

    rotating = logging.handlers.RotatingFileHandler(
        log_path or settings.log_path, maxBytes=2_000_000, backupCount=3, encoding='utf-8'
    )
    rotating.setFormatter(formatter)
    rotating.addFilter(redact)

    root = logging.getLogger()
    root.setLevel(level)
    root.handlers = [stream, rotating]

    logging.getLogger('httpx').setLevel(logging.WARNING)
    logging.getLogger('httpcore').setLevel(logging.WARNING)
