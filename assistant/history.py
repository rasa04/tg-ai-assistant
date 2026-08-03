"""Conversation history.

Messages use the OpenAI shape (`role`/`content`/`tool_calls`/`tool_call_id`)
as the common denominator between providers. Keys prefixed with `_` are
internal bookkeeping and are stripped before anything is sent to an API.
"""
import json
import logging
from typing import Any, Dict, List

from .config import settings

logger = logging.getLogger(__name__)


def public_messages(messages: List[dict]) -> List[dict]:
    """Strips internal bookkeeping keys before sending history to an API."""
    return [{k: v for k, v in m.items() if not k.startswith('_')} for m in messages]


def assistant_message(
    text: str, provider: str, raw: Any = None, tool_calls: List[dict] | None = None
) -> dict:
    message: Dict[str, Any] = {
        "role": "assistant",
        "content": text,
        "_raw": raw,
        "_provider": provider,
    }
    if tool_calls:
        message["tool_calls"] = tool_calls
    return message


def tool_result_message(call: dict, result: dict) -> dict:
    return {
        "role": "tool",
        "tool_call_id": call["id"],
        "name": call["function"]["name"],
        "content": json.dumps(result, ensure_ascii=False),
    }


UNFINISHED_RESULT = {"error": "не выполнено — подтверждение осталось без ответа"}


def repair_tool_blocks(messages: List[dict]) -> List[dict]:
    """Makes every tool block whole: answers the calls left hanging, drops the
    results whose call is gone. The provider APIs reject either on its own."""
    out: List[dict] = []
    index = 0
    while index < len(messages):
        message = messages[index]

        if message.get("role") == "assistant" and message.get("tool_calls"):
            end = index + 1
            answered = set()
            while end < len(messages) and messages[end].get("role") == "tool":
                answered.add(messages[end].get("tool_call_id"))
                end += 1
            out.append(message)
            out.extend(messages[index + 1:end])
            # A turn suspended for a confirmation nobody answered leaves calls
            # without results - but the calls *before* it already ran. Dropping
            # the block erased those too, so the model saw no trace of what it
            # had done and reissued it. Saying "not run" keeps both the record
            # honest and the block valid.
            for call in message["tool_calls"]:
                if call["id"] not in answered:
                    out.append(tool_result_message(call, UNFINISHED_RESULT))
            index = end
        elif message.get("role") == "tool":
            index += 1
        else:
            out.append(message)
            index += 1

    return out


def message_size(message: dict) -> int:
    """Rough size of a message on the wire, in characters."""
    return len(json.dumps(
        {k: v for k, v in message.items() if not k.startswith('_')},
        ensure_ascii=False, default=str,
    ))


def prepare_history(history: List[dict]) -> None:
    """Makes history safe to send: trims to the window, keeps the system
    prompt and drops tool blocks the provider APIs would reject.

    The cleanup is unconditional rather than only on overflow: a denied or
    interrupted confirmation can orphan a tool message in a short history too,
    and Cerebras answers those with 400 wrong_api_format.
    """
    system = history[0] if history and history[0].get("role") == "system" else None
    body = history[1:] if system else list(history)

    if len(history) > settings.max_history_messages:
        keep = settings.max_history_messages - (1 if system else 0)
        body = body[-keep:]

    # Counting messages is not enough: one `cat` of a big file weighs as much
    # as a dozen chat turns and would overflow the context on its own.
    # ponytail: characters, not tokens - close enough at ~4 chars per token,
    # and it needs no tokenizer dependency.
    size = sum(message_size(m) for m in body)
    while len(body) > 1 and size > settings.max_history_chars:
        size -= message_size(body.pop(0))

    # Both trims above pop whole messages without looking at roles, so they can
    # stop on an assistant turn - and Anthropic rejects a list that does not
    # open with a user one. Only cut when a user turn actually survives:
    # emptying the body trades a 400 for a worse 400.
    first_user = next(
        (i for i, m in enumerate(body) if m.get("role") == "user"), None
    )
    if first_user:
        body = body[first_user:]

    body = repair_tool_blocks(body)
    drop_stale_images(body)
    history[:] = ([system] if system else []) + body


def drop_stale_images(messages: List[dict]) -> None:
    """Keeps the pixels of the newest photo only.

    Every image is bytes in `state.pkl` and a re-billed attachment on every
    request, so an album would cost its full weight each turn.
    """
    # ponytail: older photos fall back to their text description, which is
    # what the model saw before pixels were passed at all. Keep the last N
    # instead if going back to an earlier photo turns out to matter.
    newest = True
    for message in reversed(messages):
        if "_image" not in message:
            continue
        if not newest:
            message.pop("_image")
        newest = False
