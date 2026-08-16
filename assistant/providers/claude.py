"""Anthropic (Claude) provider.

Two things make this more than a thin adapter:

* Claude's tool schema is flat (`name` / `description` / `input_schema`), and
  tool calls travel as `tool_use` / `tool_result` content blocks rather than
  OpenAI's `tool_calls` array - so history is translated in both directions.
* Claude's own turns are replayed verbatim. On current models thinking is on
  by default, and thinking blocks must come back unchanged on the same model.

Two ways to authenticate, and the difference matters:

* `ANTHROPIC_API_KEY` - a key from console.anthropic.com, sent as `x-api-key`.
  Billed per token against that account.
* `ANTHROPIC_AUTH_TOKEN` - any bearer token, sent as `Authorization: Bearer`
  plus the `oauth-2025-04-20` beta header. This is the slot for a subscription
  token (`claude setup-token` / `ant auth login`), whose quota is the
  subscription's own rolling window rather than per-token billing. Anthropic
  documents that path for Claude Code and the Agent SDK, not for arbitrary
  clients - and refuses one here with a bare 429 (no retry-after, `"message":
  "Error"`), even though `/v1/models` accepts the same token. `chat_completion`
  tells those two 429s apart so the chat gets the real reason.
"""
import asyncio
import base64
import json
import logging
import os
import time
from typing import Any, Dict, List, Optional

import anthropic

from ..config import settings
from .base import AIProvider, ChatResult, friendly_error

logger = logging.getLogger(__name__)

# Required by the API on every request, and a ceiling on thinking *plus* the
# answer - on models that think by default the two share it. 16k keeps a
# non-streaming call inside the SDK's HTTP timeout, and the bot never sends
# anything close to it to Telegram.
MAX_TOKENS = 16_000

# Thinking depth, cheapest first. Lives here because this is the only place it
# is applied (`output_config`); the menu imports it to draw its buttons.
EFFORTS = ('low', 'medium', 'high', 'xhigh', 'max')

OAUTH_BETA = "oauth-2025-04-20"


class AnthropicProvider(AIProvider):
    name = "anthropic"
    env_keys = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")
    preferred_models = (
        "claude-opus-5",
        "claude-sonnet-5",
        "claude-opus-4-8",
        "claude-haiku-4-5",
    )

    def __init__(self, api_key: str):
        super().__init__(api_key)
        self.client: Optional[anthropic.AsyncAnthropic] = None
        # When the subscription/API window is exhausted, when it reopens.
        self.limit_resets_at: float = 0.0

    @classmethod
    def uses_bearer_token(cls) -> bool:
        """True when the key came from ANTHROPIC_AUTH_TOKEN rather than an API key."""
        return not os.getenv("ANTHROPIC_API_KEY") and bool(os.getenv("ANTHROPIC_AUTH_TOKEN"))

    async def initialize(self) -> None:
        if self.uses_bearer_token():
            self.client = anthropic.AsyncAnthropic(
                auth_token=self.api_key,
                default_headers={"anthropic-beta": OAUTH_BETA},
                timeout=settings.provider_timeout,
            )
            logger.info('Anthropic: using a bearer token (subscription auth)')
        else:
            self.client = anthropic.AsyncAnthropic(
                api_key=self.api_key, timeout=settings.provider_timeout
            )
        await self.resolve_default_model()

    async def close(self) -> None:
        if self.client:
            await self.client.close()
            self.client = None

    async def fetch_models(self) -> List[str]:
        page = await self.client.models.list(limit=100)
        return sorted(model.id for model in page.data)

    @staticmethod
    def convert_tools(tools: List[dict]) -> List[dict]:
        """OpenAI-style tool schemas -> Claude's flat shape."""
        return [
            {
                "name": entry["function"]["name"],
                "description": entry["function"].get("description", ""),
                "input_schema": entry["function"].get("parameters")
                or {"type": "object", "properties": {}},
            }
            for entry in tools
        ]

    @staticmethod
    def to_messages(messages: List[dict]) -> List[dict]:
        """Rebuilds Claude messages from the shared history.

        Claude's own turns are replayed verbatim to keep thinking blocks
        intact; turns from another provider have none and degrade to text.
        Consecutive same-role messages are allowed, so a run of tool results
        needs no padding.
        """
        out: List[dict] = []
        replaying_tool_use = False

        for message in messages:
            role = message.get("role")

            if role == "system":
                continue

            if role == "tool":
                content = message.get("content") or ""
                if replaying_tool_use:
                    out.append({"role": "user", "content": [{
                        "type": "tool_result",
                        "tool_use_id": message.get("tool_call_id"),
                        "content": content,
                    }]})
                else:
                    # The call these answer came from another provider and
                    # degraded to text above, so there is no tool_use block to
                    # attach to - and a lone tool_result is a 400 that repeats
                    # every turn until /reset.
                    name = message.get("name") or "tool"
                    out.append({
                        "role": "user",
                        "content": f"Результат инструмента {name}: {content}",
                    })
                continue

            if role == "assistant":
                raw = message.get("_raw") if message.get("_provider") == "anthropic" else None
                if raw is not None:
                    out.append({"role": "assistant", "content": raw})
                    replaying_tool_use = bool(message.get("tool_calls"))
                    continue

                replaying_tool_use = False
                text = message.get("content") or ""
                if message.get("tool_calls"):
                    names = ", ".join(
                        call["function"]["name"] for call in message["tool_calls"]
                    )
                    text = f"{text}\n[вызваны инструменты: {names}]".strip()
                if text.strip():
                    out.append({"role": "assistant", "content": text})
                continue

            replaying_tool_use = False
            image = message.get("_image")
            if image:
                blocks: List[dict] = [{
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": image["mime"],
                        "data": base64.standard_b64encode(image["data"]).decode(),
                    },
                }]
                # The caption, not the stored content: that one holds another
                # model's description of this same image, and sending both
                # invites Claude to answer about the description instead.
                if image.get("caption"):
                    blocks.append({"type": "text", "text": image["caption"]})
                out.append({"role": "user", "content": blocks})
                continue

            text = message.get("content") or ""
            if text.strip():
                out.append({"role": "user", "content": text})

        return out

    def note_rate_limit(self, exc: Exception) -> None:
        """Remembers when the window reopens, from the 429's retry-after.

        No header means no window to sit out, so this has to stay 0.0 - that
        absence is the entire tell for a subscription token being refused, and
        `time.time() + 0` is a large truthy float that hid it.
        """
        response = getattr(exc, 'response', None)
        headers = getattr(response, 'headers', None) or {}
        retry_after = headers.get('retry-after')
        try:
            self.limit_resets_at = time.time() + int(retry_after) if retry_after else 0.0
        except (TypeError, ValueError):
            self.limit_resets_at = 0.0

    def limit_hint(self) -> str:
        if self.limit_resets_at <= time.time():
            return ""
        minutes = round((self.limit_resets_at - time.time()) / 60)
        return f" Лимит обновится примерно через {minutes} мин."

    async def chat_completion(
        self, messages: List[dict], model: str, tools: Optional[List[dict]] = None,
        effort: str = "",
    ) -> ChatResult:
        try:
            system = next(
                (m["content"] for m in messages if m.get("role") == "system"), None
            )
            params: Dict[str, Any] = {
                "model": model,
                "max_tokens": MAX_TOKENS,
                # Not public_messages(): it strips `_raw`/`_provider`, which is
                # exactly what to_messages needs to replay a turn verbatim. It
                # builds every message from scratch, so nothing internal leaks.
                "messages": self.to_messages(messages),
            }
            if system:
                params["system"] = system
            if tools:
                params["tools"] = self.convert_tools(tools)
            # Opt-in, because `effort` is a 400 on the older models the same
            # menu offers (haiku-4-5, sonnet-4-5) - an unset knob keeps every
            # model working, a set one cuts the bill on those that take it.
            # Выбор пользователя в меню бьёт ANTHROPIC_EFFORT: переменная - это
            # дефолт машины, а меню - то, что человек только что нажал.
            chosen = effort or settings.claude_effort
            if chosen:
                params["output_config"] = {"effort": chosen}
            # ponytail: thinking is left alone. On opus-5 it is on by default,
            # and turning it off there is how a tool call comes back as plain
            # text that never runs - a worse failure than the tokens it saves.

            response = await asyncio.wait_for(
                self.client.messages.create(**params),
                timeout=settings.provider_timeout,
            )

            texts, tool_calls = [], []
            for block in response.content:
                if block.type == "text":
                    texts.append(block.text)
                elif block.type == "tool_use":
                    tool_calls.append({
                        "id": block.id,
                        "type": "function",
                        "function": {
                            "name": block.name,
                            "arguments": json.dumps(block.input or {}, ensure_ascii=False),
                        },
                    })

            usage = response.usage
            tokens = (getattr(usage, 'input_tokens', 0) or 0) + (
                getattr(usage, 'output_tokens', 0) or 0
            )
            content = "".join(texts)
            logger.info(
                'Anthropic %s -> %d chars, %d tool calls, %d tokens (%s)',
                model, len(content), len(tool_calls), tokens, response.stop_reason,
            )

            if response.stop_reason == "refusal" and not content:
                return ChatResult(error="Модель отклонила запрос.", tokens=tokens)

            return ChatResult(
                text=content,
                tool_calls=tool_calls,
                raw=response.content,
                tokens=tokens,
            )

        except asyncio.TimeoutError:
            logger.error('Anthropic timed out after %ss', settings.provider_timeout)
            return ChatResult(error="Таймаут ответа от Claude")
        except anthropic.RateLimitError as exc:
            self.note_rate_limit(exc)
            logger.warning('Anthropic rate limited: %s', exc)
            # A real quota 429 carries retry-after. A subscription token gets a
            # bare one instead: /v1/models answers it, /v1/messages does not.
            if self.uses_bearer_token() and not self.limit_resets_at:
                return ChatResult(
                    error="Claude: токен подписки этот API не обслуживает — он "
                          "работает только в Claude Code. Нужен ключ с "
                          "console.anthropic.com в ANTHROPIC_API_KEY."
                )
            return ChatResult(
                error=f"Claude: лимит запросов исчерпан.{self.limit_hint()}"
            )
        except anthropic.BadRequestError as exc:
            logger.error('Anthropic rejected the request: %s', exc)
            if "credit balance" in str(exc).lower():
                return ChatResult(
                    error="Claude: кончились кредиты. Пополните баланс на "
                          "console.anthropic.com → Plans & Billing. Подписка "
                          "Pro/Max на API не распространяется."
                )
            return ChatResult(error=friendly_error("Claude", exc))
        except anthropic.AuthenticationError as exc:
            logger.error('Anthropic rejected the credentials: %s', exc)
            return ChatResult(
                error="Claude: токен отклонён. Ключ из console.anthropic.com кладётся "
                      "в ANTHROPIC_API_KEY, токен подписки — в ANTHROPIC_AUTH_TOKEN."
            )
        except Exception as exc:
            logger.error('Anthropic failed: %s: %s', type(exc).__name__, exc)
            return ChatResult(error=friendly_error("Claude", exc))
