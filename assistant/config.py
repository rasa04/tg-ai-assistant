"""Runtime configuration.

Everything tunable lives here. `settings` is built once at import time and
never raises, so modules and tests can import it freely; `validate()` is what
refuses to start a misconfigured bot.
"""
import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_DIR.parent

load_dotenv(PROJECT_ROOT / '.env')

logger = logging.getLogger(__name__)


def parse_user_ids(raw: str) -> frozenset[int]:
    """Parses a space/comma separated list of Telegram user ids."""
    ids = set()
    for chunk in re.split(r'[,\s]+', (raw or '').strip()):
        if not chunk:
            continue
        try:
            ids.add(int(chunk))
        except ValueError:
            logger.warning('Ignoring non-numeric entry in AUTHORIZED_USERS: %r', chunk)
    return frozenset(ids)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        logger.warning('%s is not an integer, using %s', name, default)
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        logger.warning('%s is not a number, using %s', name, default)
        return default


def _load_file_config(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning('Ignoring unreadable %s: %s', path, exc)
        return {}


@dataclass(frozen=True)
class Settings:
    telegram_token: str | None
    authorized_users: frozenset[int]
    file_config: dict = field(default_factory=dict, repr=False)

    # Conversation
    max_history_messages: int = 24
    max_tool_rounds: int = 5
    max_message_age: int = 300

    # Access control
    rate_limit_window: int = 60
    max_requests_per_window: int = 20
    chat_cache_ttl: int = 300
    confirmation_ttl: int = 300

    # Providers
    provider_timeout: float = 90.0
    model_list_ttl: int = 600

    # Tools
    shell_timeout_default: int = 30
    shell_timeout_max: int = 120

    log_path: Path = PROJECT_ROOT / 'bot.log'

    @classmethod
    def from_env(cls) -> "Settings":
        config_path = Path(os.getenv('AI_BOT_CONFIG') or PROJECT_ROOT / 'config.json')
        file_config = _load_file_config(config_path)
        return cls(
            telegram_token=(
                os.getenv('TELEGRAM_BOT_TOKEN') or file_config.get('telegram_token')
            ),
            authorized_users=parse_user_ids(os.getenv('AUTHORIZED_USERS', '')),
            file_config=file_config,
            max_history_messages=_env_int('MAX_HISTORY_MESSAGES', 24),
            max_tool_rounds=_env_int('MAX_TOOL_ROUNDS', 5),
            max_message_age=_env_int('MAX_MESSAGE_AGE', 300),
            rate_limit_window=_env_int('RATE_LIMIT_WINDOW', 60),
            max_requests_per_window=_env_int('MAX_REQUESTS_PER_WINDOW', 20),
            chat_cache_ttl=_env_int('CHAT_CACHE_TTL', 300),
            confirmation_ttl=_env_int('CONFIRMATION_TTL', 300),
            provider_timeout=_env_float('PROVIDER_TIMEOUT', 90.0),
            model_list_ttl=_env_int('MODEL_LIST_TTL', 600),
            shell_timeout_default=_env_int('SHELL_TIMEOUT_DEFAULT', 30),
            shell_timeout_max=_env_int('SHELL_TIMEOUT_MAX', 120),
        )

    def validate(self) -> None:
        """Raises if the bot cannot meaningfully start."""
        if not self.telegram_token:
            raise RuntimeError('TELEGRAM_BOT_TOKEN is required (see .env.dist)')
        if not self.authorized_users:
            raise RuntimeError(
                'AUTHORIZED_USERS must list at least one Telegram user id, '
                'otherwise the bot would answer nobody (see .env.dist)'
            )


settings = Settings.from_env()
