"""Google Gemini provider.

Two things make this more than a thin adapter:

* Tool schemas must be `FunctionDeclaration`s, not OpenAI dicts, and Gemini
  rejects an object schema with no properties or with `default` keys.
* From Gemini 3 on, a `function_call` part carries a `thought_signature` that
  the API demands back when the turn is replayed. It cannot be reconstructed,
  so Gemini's own turns are stored raw and replayed verbatim.
"""
import asyncio
import json
import logging
import re
from typing import List, Optional

from google import genai
from google.genai import types

from ..config import settings
from .base import AIProvider, ChatResult

logger = logging.getLogger(__name__)


class GoogleAIProvider(AIProvider):
    name = "google"
    env_keys = ("GOOGLE_AI_API_KEY", "GOOGLE_API_KEY")
    config_keys = ("google_ai_token",)
    preferred_models = (
        "gemini-3.5-flash",
        "gemini-flash-latest",
        "gemini-3-flash-preview",
        "gemini-2.0-flash",
    )

    # models.list() also returns image, speech, music and research endpoints,
    # which cannot serve a chat turn.
    EXCLUDE_RE = re.compile(
        r'(tts|image|audio|lyria|veo|imagen|robotics|embedding|aqa|'
        r'computer-use|deep-research|antigravity|nano-banana|customtools)',
        re.I,
    )

    def __init__(self, api_key: str):
        super().__init__(api_key)
        self.client: Optional[genai.Client] = None

    async def initialize(self) -> None:
        self.client = genai.Client(api_key=self.api_key)
        await self.resolve_default_model()

    async def close(self) -> None:
        self.client = None

    async def fetch_models(self) -> List[str]:
        def _list() -> List[str]:
            names = []
            for model in self.client.models.list():
                actions = getattr(model, 'supported_actions', None) or ()
                if 'generateContent' not in actions:
                    continue
                name = (model.name or '').removeprefix('models/')
                if not name.startswith('gemini') or self.EXCLUDE_RE.search(name):
                    continue
                names.append(name)
            return names

        # models.list() is synchronous and would otherwise block the event loop.
        return sorted(await asyncio.to_thread(_list))

    @staticmethod
    def convert_tools(tools: List[dict]) -> List[types.Tool]:
        """OpenAI-style tool schemas -> Gemini FunctionDeclarations."""
        declarations = []
        for entry in tools:
            function = entry["function"]
            parameters = json.loads(json.dumps(function.get("parameters") or {}))

            def strip_defaults(node):
                if isinstance(node, dict):
                    node.pop("default", None)
                    for value in node.values():
                        strip_defaults(value)
                elif isinstance(node, list):
                    for value in node:
                        strip_defaults(value)

            strip_defaults(parameters)
            if not parameters.get("properties"):
                parameters = None

            declarations.append(types.FunctionDeclaration(
                name=function["name"],
                description=function.get("description", ""),
                parameters=parameters,
            ))
        return [types.Tool(function_declarations=declarations)]

    @staticmethod
    def to_contents(messages: List[dict]) -> List[types.Content]:
        """Rebuilds Gemini contents from the shared history.

        Gemini's own assistant turns are replayed verbatim to preserve their
        thought signatures; turns produced by another provider have no
        signature to preserve and degrade to plain text instead.
        """
        contents: List[types.Content] = []
        replaying_function_call = False

        for message in messages:
            role = message.get("role")

            if role == "system":
                continue

            if role == "tool":
                name = message.get("name") or "tool"
                if replaying_function_call:
                    try:
                        payload = json.loads(message.get("content") or "{}")
                    except json.JSONDecodeError:
                        payload = {"result": message.get("content")}
                    if not isinstance(payload, dict):
                        payload = {"result": payload}
                    contents.append(types.Content(role="user", parts=[
                        types.Part(function_response=types.FunctionResponse(
                            name=name, response=payload))
                    ]))
                else:
                    contents.append(types.Content(role="user", parts=[
                        types.Part(text=f"Результат инструмента {name}: "
                                        f"{message.get('content')}")
                    ]))
                continue

            if role == "assistant":
                raw = message.get("_raw") if message.get("_provider") == "google" else None
                if raw is not None:
                    contents.append(raw)
                    replaying_function_call = bool(message.get("tool_calls"))
                    continue

                replaying_function_call = False
                text = message.get("content") or ""
                if message.get("tool_calls"):
                    names = ", ".join(
                        call["function"]["name"] for call in message["tool_calls"]
                    )
                    text = f"{text}\n[вызваны инструменты: {names}]".strip()
                if text.strip():
                    contents.append(types.Content(
                        role="model", parts=[types.Part(text=text)]))
                continue

            replaying_function_call = False
            text = message.get("content") or ""
            if text.strip():
                contents.append(types.Content(
                    role="user", parts=[types.Part(text=text)]))

        return contents

    async def chat_completion(
        self, messages: List[dict], model: str, tools: Optional[List[dict]] = None
    ) -> ChatResult:
        try:
            system_instruction = next(
                (m["content"] for m in messages if m.get("role") == "system"), None
            )
            config = types.GenerateContentConfig(
                system_instruction=system_instruction,
                tools=self.convert_tools(tools) if tools else None,
            )
            response = await asyncio.wait_for(
                self.client.aio.models.generate_content(
                    model=model, contents=self.to_contents(messages), config=config
                ),
                timeout=settings.provider_timeout,
            )

            candidate = (response.candidates or [None])[0]
            parts = (candidate.content.parts if candidate and candidate.content else None) or []

            tool_calls, texts = [], []
            for index, part in enumerate(parts):
                call = getattr(part, 'function_call', None)
                if call:
                    tool_calls.append({
                        "id": call.id or f"call_{index}",
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": json.dumps(
                                dict(call.args or {}), ensure_ascii=False
                            ),
                        },
                    })
                elif getattr(part, 'text', None):
                    texts.append(part.text)

            content = "".join(texts)
            if not content and not tool_calls:
                feedback = getattr(response, 'prompt_feedback', None)
                if feedback and getattr(feedback, 'block_reason', None):
                    return ChatResult(error=f"Ответ заблокирован: {feedback.block_reason}")

            logger.info(
                'Google %s -> %d chars, %d tool calls', model, len(content), len(tool_calls)
            )
            return ChatResult(
                text=content,
                tool_calls=tool_calls,
                raw=candidate.content if candidate else None,
            )

        except asyncio.TimeoutError:
            logger.error('Google timed out after %ss', settings.provider_timeout)
            return ChatResult(error="Таймаут ответа от Google")
        except Exception as exc:
            logger.error('Google failed: %s: %s', type(exc).__name__, exc)
            return ChatResult(error=f"Ошибка Google: {exc}")
