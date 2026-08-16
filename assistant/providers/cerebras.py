"""Cerebras provider - natively OpenAI-shaped, so history passes through."""
import asyncio
import logging
from typing import Any, Dict, List, Optional

from cerebras.cloud.sdk import AsyncCerebras

from ..config import settings
from ..history import public_messages
from .base import AIProvider, ChatResult, friendly_error

logger = logging.getLogger(__name__)


class CerebrasProvider(AIProvider):
    name = "cerebras"
    env_keys = ("CEREBRAS_API_KEY", "CEREBRAS_API_TOKEN")
    preferred_models = ("gpt-oss-120b", "zai-glm-4.7", "gemma-4-31b")

    def __init__(self, api_key: str):
        super().__init__(api_key)
        self.client: Optional[AsyncCerebras] = None

    async def initialize(self) -> None:
        self.client = AsyncCerebras(api_key=self.api_key, timeout=settings.provider_timeout)
        await self.resolve_default_model()

    async def close(self) -> None:
        if self.client:
            await self.client.close()
            self.client = None

    async def fetch_models(self) -> List[str]:
        response = await self.client.models.list()
        return sorted(model.id for model in response.data)

    async def chat_completion(
        self, messages: List[dict], model: str, tools: Optional[List[dict]] = None,
        effort: str = "",
    ) -> ChatResult:
        try:
            params: Dict[str, Any] = {
                "messages": public_messages(messages),
                "model": model,
            }
            if tools:
                params["tools"] = tools
                params["tool_choice"] = "auto"

            response = await asyncio.wait_for(
                self.client.chat.completions.create(**params),
                timeout=settings.provider_timeout,
            )
            message = response.choices[0].message

            tool_calls = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments or "{}",
                    },
                }
                for call in (getattr(message, 'tool_calls', None) or [])
            ]
            content = message.content or ""
            tokens = getattr(response.usage, 'total_tokens', 0) or 0
            logger.info(
                'Cerebras %s -> %d chars, %d tool calls, %d tokens',
                model, len(content), len(tool_calls), tokens,
            )
            return ChatResult(text=content, tool_calls=tool_calls, tokens=tokens)

        except asyncio.TimeoutError:
            logger.error('Cerebras timed out after %ss', settings.provider_timeout)
            return ChatResult(error="Таймаут ответа от Cerebras")
        except Exception as exc:
            logger.error('Cerebras failed: %s: %s', type(exc).__name__, exc)
            return ChatResult(error=friendly_error("Cerebras", exc))
