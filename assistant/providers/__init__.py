"""Providers.

Adding one: subclass `AIProvider` in a new module, declare `env_keys`, and add
it to `PROVIDERS`. Whichever providers have a key configured are initialized
at startup.

The order of `PROVIDERS` is the preference order: the first one that comes up
becomes the startup default, and the /model menu lists them the same way. It
only decides the default - a user who has picked their own keeps it.
"""
import logging
from typing import Dict

from .base import AIProvider
from .cerebras import CerebrasProvider
from .claude import AnthropicProvider
from .google import GoogleAIProvider

logger = logging.getLogger(__name__)

# Порядок решает дефолт: с ним говорит каждый, кто не открывал /model.
# Gemini первым не за качество вообще, а за русский - открытые модели
# ломают морфологию («полутрёх»), - и за то, что он один читает голос
# и фото. Cerebras вторым: он быстрый и служит запасной ногой, когда
# Google отдаёт 503.
PROVIDERS = (GoogleAIProvider, CerebrasProvider, AnthropicProvider)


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
            'CEREBRAS_API_KEY or GOOGLE_AI_API_KEY '
            '(see .env.dist)'
        )
    return ready

