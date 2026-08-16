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
        # A tool has brought back text somebody else wrote, and that text is
        # model input now. Whatever it talks the model into doing next gets a
        # ⚠️ card in front of it - read_file and the whitelisted shell commands
        # would otherwise run unseen.
        if ctx.tainted and not ctx.confirmed:
            return calls[index:]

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


def pending_command(calls: List[dict]) -> str:
    """The human-readable thing the first parked call wants to do."""
    try:
        args = json.loads(calls[0]["function"]["arguments"] or "{}")
    except json.JSONDecodeError:
        args = {}
    # Bounded because it goes straight into a Telegram message: write_file's
    # arguments carry the entire new file body, and a reply over 4096 chars
    # fails - which used to leave the confirmation armed with nothing on
    # screen to describe it. Head *and* tail, because approving a command whose
    # end was never shown is approving it blind.
    shown = args.get("command") or f'{calls[0]["function"]["name"]}({args})'
    return shown if len(shown) <= 500 else f'{shown[:347]}\n…\n{shown[-150:]}'


async def run_turn(
    history: List[dict], providers: Dict[str, AIProvider],
    provider_name: str, model: str, user_id: int,
    chat_id: Optional[int] = None, tainted: bool = False, effort: str = "",
) -> TurnResult:
    """Drives the conversation until the model answers or the round limit hits.

    `chat_id` is where the answer will be published - the owner-only tools
    refuse a group even when the owner is the one asking. It defaults to None
    so a caller that forgets it loses those tools rather than leaks through
    them.
    """
    provider = providers[provider_name]
    tools = tool_schemas() if is_admin(user_id) and provider.supports_tools else None
    ctx = ToolContext(user_id=user_id, chat_id=chat_id, tainted=tainted)
    tokens = 0

    for _ in range(settings.max_tool_rounds):
        prepare_history(history)
        # No fallback to another provider: a silent switch answers as someone
        # else and hides why the chosen one refused.
        result = await providers[provider_name].chat_completion(
            history, model, tools, effort=effort
        )
        tokens += result.tokens

        if result.error:
            return TurnResult(text=f"⚠️ {result.error}", tokens=tokens)

        if result.tool_calls:
            history.append(assistant_message(
                result.text, provider_name, result.raw, result.tool_calls
            ))
            remaining = await execute_calls(result.tool_calls, history, ctx)
            if remaining is not None:
                return TurnResult(
                    confirm=pending_command(remaining), pending=remaining,
                    tokens=tokens,
                )
            continue

        history.append(assistant_message(result.text, provider_name, result.raw))
        return TurnResult(text=result.text, tokens=tokens)

    return TurnResult(
        text=f"⚠️ Достигнут лимит в {settings.max_tool_rounds} раундов вызова инструментов.",
        tokens=tokens,
    )


async def resume_turn(
    history: List[dict], calls: List[dict], approved: bool,
    providers: Dict[str, AIProvider], provider_name: str, model: str, user_id: int,
    chat_id: Optional[int] = None, effort: str = "",
) -> TurnResult:
    """Continues a turn that stopped for a confirmation."""
    # One context for the whole resumption, so a tool that taints it during the
    # approved call still guards the calls behind it and the rounds after.
    ctx = ToolContext(user_id=user_id, chat_id=chat_id)
    if approved:
        logger.info('User %s approved %s', user_id, calls[0]["function"]["name"])
        # Only the head runs confirmed - the calls behind it were never shown.
        ctx.confirmed = True
        await execute_calls(calls[:1], history, ctx)
        ctx.confirmed = False
        rest = calls[1:]
    else:
        logger.info('User %s denied %s', user_id, calls[0]["function"]["name"])
        # Every parked call still needs a result, or the next request is rejected.
        for call in calls:
            history.append(tool_result_message(call, DENIED_RESULT))
        rest = []

    if rest:
        remaining = await execute_calls(rest, history, ctx)
        if remaining is not None:
            return TurnResult(confirm=pending_command(remaining), pending=remaining)

    return await run_turn(
        history, providers, provider_name, model, user_id, chat_id, ctx.tainted,
        effort=effort,
    )
