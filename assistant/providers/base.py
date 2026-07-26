"""Provider interface.

A provider translates the shared OpenAI-style history into its own API and
returns a `ChatResult`. Adding one means subclassing `AIProvider`, declaring
which environment variables hold its key, and registering it - see
`assistant/providers/__init__.py`.
"""
import logging
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, List, Optional

from ..config import settings

logger = logging.getLogger(__name__)


@dataclass
class ChatResult:
    """One assistant turn, normalised across providers."""
    text: str = ""
    tool_calls: List[dict] = field(default_factory=list)
    # The provider-native turn, replayed verbatim on the next request. Gemini 3
    # signs function_call parts and rejects history where that signature is
    # missing, so it cannot be rebuilt from the normalised form.
    raw: Any = None
    error: Optional[str] = None


class AIProvider(ABC):
    name: str = ""
    # Environment variables and config.json keys that may hold the API key.
    env_keys: tuple[str, ...] = ()
    config_keys: tuple[str, ...] = ()
    # Models to prefer as the default, best first.
    preferred_models: tuple[str, ...] = ()

    def __init__(self, api_key: str):
        self.api_key = api_key
        self.default_model: str = self.preferred_models[0] if self.preferred_models else ""
        self._models: List[str] = []
        self._models_fetched_at: float = 0.0

    @classmethod
    def find_api_key(cls, file_config: dict) -> Optional[str]:
        for key in cls.env_keys:
            value = os.getenv(key)
            if value:
                return value
        for key in cls.config_keys:
            value = file_config.get(key)
            if value:
                return value
        return None

    @abstractmethod
    async def initialize(self) -> None:
        """Creates the client and resolves `default_model` from live models."""

    @abstractmethod
    async def close(self) -> None: ...

    @abstractmethod
    async def fetch_models(self) -> List[str]:
        """Returns the chat-capable model ids this account can actually use."""

    @abstractmethod
    async def chat_completion(
        self, messages: List[dict], model: str, tools: Optional[List[dict]] = None
    ) -> ChatResult: ...

    async def list_models(self) -> List[str]:
        """Cached model list; the API is only re-queried after the TTL."""
        if self._models and time.time() - self._models_fetched_at < settings.model_list_ttl:
            return self._models
        try:
            models = await self.fetch_models()
        except Exception as exc:
            logger.warning('%s: model listing failed: %s', self.name, exc)
            models = []
        if models:
            self._models = models
            self._models_fetched_at = time.time()
        return self._models

    def invalidate_models(self) -> None:
        self._models_fetched_at = 0.0

    def pick_default_model(self, models: List[str]) -> str:
        """First preferred model that this account actually has."""
        for candidate in self.preferred_models:
            if candidate in models:
                return candidate
        if models:
            return models[0]
        return self.preferred_models[0] if self.preferred_models else ""

    async def resolve_default_model(self) -> None:
        models = await self.list_models()
        self.default_model = self.pick_default_model(models)
        logger.info(
            '%s ready: %d models, default=%s', self.name, len(models), self.default_model
        )
