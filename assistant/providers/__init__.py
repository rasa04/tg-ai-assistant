"""Providers.

Adding one: subclass `AIProvider` in a new module, declare `env_keys`, and add
it to `PROVIDERS`. Whichever providers have a key configured are initialized
at startup.
"""
import logging
from typing import Dict

from .base import AIProvider, ChatResult
from .cerebras import CerebrasProvider
from .claude import AnthropicProvider
from .google import GoogleAIProvider

logger = logging.getLogger(__name__)

PROVIDERS = (AnthropicProvider, CerebrasProvider, GoogleAIProvider)


async def build_providers() -> Dict[str, AIProvider]:
    """Instantiates every provider that has an API key, skipping the ones that
    fail to start so a single broken key cannot take the bot down."""
    ready: Dict[str, AIProvider] = {}

    for cls in PROVIDERS:
        api_key = cls.find_api_key()
        if not api_key:
            logger.info('Provider %s skipped: no API key configured', cls.name)
            continue
        provider = cls(api_key)
        try:
            await provider.initialize()
        except Exception as exc:
            logger.error('Provider %s failed to initialize: %s', cls.name, exc)
            continue
        ready[cls.name] = provider

    if not ready:
        raise RuntimeError(
            'No AI provider could be initialized - set ANTHROPIC_API_KEY, '
            'ANTHROPIC_AUTH_TOKEN, CEREBRAS_API_KEY or GOOGLE_AI_API_KEY '
            '(see .env.dist)'
        )
    return ready


__all__ = [
    "AIProvider",
    "AnthropicProvider",
    "ChatResult",
    "CerebrasProvider",
    "GoogleAIProvider",
    "PROVIDERS",
    "build_providers",
]
