"""Runtime configuration.

Everything tunable lives here. `settings` is built once at import time and
never raises, so modules and tests can import it freely; `validate()` is what
refuses to start a misconfigured bot.
"""
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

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


def _env(name: str, default: Any, cast: Callable = int) -> Any:
    try:
        return cast(os.getenv(name, default))
    except (TypeError, ValueError):
        logger.warning('%s is not a %s, using %s', name, cast.__name__, default)
        return default


@dataclass(frozen=True)
class Settings:
    telegram_token: str | None
    authorized_users: frozenset[int]

    # Conversation
    max_history_messages: int = 24
    max_history_chars: int = 60_000
    history_ttl: int = 86_400
    max_tool_rounds: int = 5
    max_message_age: int = 300

    # Access control
    # The one account that gets /lid, the vampire mode and the owner buttons in
    # /menu, and the address the skill delivers to. Not just an authorized user:
    # that set holds several accounts and a whole group inherits access from any
    # one of them. 0 means nobody.
    owner_id: int = 0
    rate_limit_window: int = 60
    max_requests_per_window: int = 20
    chat_cache_ttl: int = 300
    confirmation_ttl: int = 300

    # Providers
    provider_timeout: float = 90.0
    model_list_ttl: int = 600
    # Claude only, and off unless set: thinking depth and token spend, one of
    # low/medium/high/xhigh/max. The API defaults to `high`, which is more than
    # a chat needs once the tokens are billed.
    claude_effort: str = ''

    # Tools
    shell_timeout_default: int = 30
    shell_timeout_max: int = 120

    log_path: Path = PROJECT_ROOT / 'bot.log'

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            telegram_token=os.getenv('TELEGRAM_BOT_TOKEN'),
            authorized_users=parse_user_ids(os.getenv('AUTHORIZED_USERS', '')),
            owner_id=_env('OWNER_CHAT_ID', 0),
            # Only the knobs .env.dist documents are read from the environment.
            # The rest are dataclass defaults: an override nobody can discover
            # without reading this file is not a setting, it is a constant.
            max_history_messages=_env('MAX_HISTORY_MESSAGES', 24),
            max_requests_per_window=_env('MAX_REQUESTS_PER_WINDOW', 20),
            provider_timeout=_env('PROVIDER_TIMEOUT', 90.0, float),
            claude_effort=os.getenv('ANTHROPIC_EFFORT', '').strip(),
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
