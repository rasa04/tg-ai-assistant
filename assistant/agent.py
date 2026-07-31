"""The agent loop: model -> tools -> model, until a final answer.

Nothing here talks to Telegram. A turn returns a `TurnResult` saying what to
say, what to ask about and what to park; `handlers/turn.py` is what puts that
on the screen. That keeps the loop testable with nothing but fake providers.

A tool that needs confirmation suspends the turn. The calls that have not run
yet come back as `pending`, so the loop can resume later with history still
consistent - every tool_call must end up with a matching result, or the
provider APIs reject the next request.
"""
import json
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .access import is_admin
from .config import settings
from .history import assistant_message, prepare_history, tool_result_message
from .providers import AIProvider
from .tools import ToolContext, execute_tool, tool_schemas

logger = logging.getLogger(__name__)

DENIED_RESULT = {"error": "Пользователь отклонил выполнение"}
UNAUTHORIZED_RESULT = {"error": "Инструменты доступны только авторизованным пользователям"}


@dataclass
class TurnResult:
    """What came out of a turn, in terms the handlers can act on."""
    text: str = ""
    # Set when a tool wants a yes: the command to show, and the calls to park.
    confirm: Optional[str] = None
    pending: List[dict] = field(default_factory=list)
    tokens: int = 0
    # The provider that actually answered, which may not be the one asked.
    provider: str = ""
    model: str = ""


async def execute_calls(
    calls: List[dict], history: List[dict], ctx: ToolContext
) -> Optional[List[dict]]:
    """Runs tool calls in order, appending each result to history.

    Returns the calls still to run when one needs confirmation, or None when
    they all completed.
    """
    # Unauthorized users are never sent the tool schemas, so this only fires on
    # a hallucinated call - but that is exactly the case worth stopping here,
    # where every path to a tool converges.
    if not is_admin(ctx.user_id):
        for call in calls:
            history.append(tool_result_message(call, UNAUTHORIZED_RESULT))
        return None

    for index, call in enumerate(calls):
        name = call["function"]["name"]
        try:
            args = json.loads(call["function"]["arguments"] or "{}")
        except json.JSONDecodeError:
            history.append(tool_result_message(call, {"error": "invalid JSON arguments"}))
            continue

        logger.info('Tool call: %s(%s)', name, args)
        result = await execute_tool(name, args, ctx)

        if result.get("confirmation_required"):
            return calls[index:]

        history.append(tool_result_message(call, result))

    return None


async def complete(
    providers: Dict[str, AIProvider], name: str, model: str,
    history: List[dict], tools: Optional[List[dict]],
) -> tuple:
    """One model request, retried on another provider if this one errors.

    Gemini's free tier is spent after 20 requests a day and answers everything
    else with RESOURCE_EXHAUSTED; while a second provider is alive there is
    nothing to bother the user with. Returns (result, name, model) so the
    caller keeps talking to whoever actually answered.
    """
    result = await providers[name].chat_completion(history, model, tools)
    if not result.error:
        return result, name, model

    for spare_name, spare in providers.items():
        if spare_name == name:
            continue
        logger.warning(
            '%s failed (%s), retrying on %s', name, result.error, spare_name
        )
        retry = await spare.chat_completion(history, spare.default_model, tools)
        if not retry.error:
            return retry, spare_name, spare.default_model

    return result, name, model


def pending_command(calls: List[dict]) -> str:
    """The human-readable thing the first parked call wants to do."""
    try:
        args = json.loads(calls[0]["function"]["arguments"] or "{}")
    except json.JSONDecodeError:
        args = {}
    return args.get("command") or f'{calls[0]["function"]["name"]}({args})'


def pending_result(calls: List[dict], command: str, tokens: int,
                   provider: str, model: str) -> TurnResult:
    return TurnResult(
        confirm=command, pending=calls, tokens=tokens, provider=provider, model=model
    )


async def run_turn(
    history: List[dict], providers: Dict[str, AIProvider],
    provider_name: str, model: str, user_id: int,
) -> TurnResult:
    """Drives the conversation until the model answers or the round limit hits."""
    tools = tool_schemas() if is_admin(user_id) else None
    ctx = ToolContext(user_id=user_id)
    tokens = 0

    for _ in range(settings.max_tool_rounds):
        prepare_history(history)
        result, provider_name, model = await complete(
            providers, provider_name, model, history, tools
        )
        tokens += result.tokens

        if result.error:
            return TurnResult(text=f"⚠️ {result.error}", tokens=tokens,
                              provider=provider_name, model=model)

        if result.tool_calls:
            history.append(assistant_message(
                result.text, provider_name, result.raw, result.tool_calls
            ))
            remaining = await execute_calls(result.tool_calls, history, ctx)
            if remaining is not None:
                return pending_result(
                    remaining, pending_command(remaining), tokens, provider_name, model
                )
            continue

        history.append(assistant_message(result.text, provider_name, result.raw))
        return TurnResult(text=result.text, tokens=tokens,
                          provider=provider_name, model=model)

    return TurnResult(
        text=f"⚠️ Достигнут лимит в {settings.max_tool_rounds} раундов вызова инструментов.",
        tokens=tokens, provider=provider_name, model=model,
    )


async def resume_turn(
    history: List[dict], calls: List[dict], approved: bool,
    providers: Dict[str, AIProvider], provider_name: str, model: str, user_id: int,
) -> TurnResult:
    """Continues a turn that stopped for a confirmation."""
    if approved:
        logger.info('User %s approved %s', user_id, calls[0]["function"]["name"])
        # Only the head runs confirmed - the calls behind it were never shown.
        await execute_calls(calls[:1], history, ToolContext(user_id=user_id, confirmed=True))
        rest = calls[1:]
    else:
        logger.info('User %s denied %s', user_id, calls[0]["function"]["name"])
        # Every parked call still needs a result, or the next request is rejected.
        for call in calls:
            history.append(tool_result_message(call, DENIED_RESULT))
        rest = []

    if rest:
        remaining = await execute_calls(rest, history, ToolContext(user_id=user_id))
        if remaining is not None:
            return pending_result(
                remaining, pending_command(remaining), 0, provider_name, model
            )

    return await run_turn(history, providers, provider_name, model, user_id)
