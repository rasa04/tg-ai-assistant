"""Provider registry.

Adding a provider: subclass `AIProvider` in a new module, decorate it with
`@register_provider`, declare `env_keys`, and import it below. Whichever
providers have a key configured are initialized at startup.
"""
import logging
from typing import Dict, List, Type

from ..config import settings
from .base import AIProvider, ChatResult

logger = logging.getLogger(__name__)

_REGISTRY: Dict[str, Type[AIProvider]] = {}


def register_provider(cls: Type[AIProvider]) -> Type[AIProvider]:
    _REGISTRY[cls.name] = cls
    return cls


def registered_providers() -> List[Type[AIProvider]]:
    return list(_REGISTRY.values())


from .cerebras import CerebrasProvider  # noqa: E402
from .google import GoogleAIProvider  # noqa: E402

register_provider(CerebrasProvider)
register_provider(GoogleAIProvider)


async def build_providers() -> Dict[str, AIProvider]:
    """Instantiates every provider that has an API key, skipping the ones that
    fail to start so a single broken key cannot take the bot down."""
    ready: Dict[str, AIProvider] = {}

    for cls in registered_providers():
        api_key = cls.find_api_key(settings.file_config)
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
            'No AI provider could be initialized - set CEREBRAS_API_KEY '
            'or GOOGLE_AI_API_KEY (see .env.dist)'
        )
    return ready


__all__ = [
    "AIProvider",
    "ChatResult",
    "CerebrasProvider",
    "GoogleAIProvider",
    "build_providers",
    "register_provider",
    "registered_providers",
]
