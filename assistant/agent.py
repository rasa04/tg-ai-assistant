"""The agent loop: model -> tools -> model, until a final answer.

A tool that needs confirmation suspends the turn. The calls that have not run
yet are parked in `chat_data['pending']`, so the loop can resume later with
history still consistent - every tool_call must end up with a matching result,
or the provider APIs reject the next request.
"""
import html
import json
import logging
import time
from typing import Dict, List, Optional

from telegram import InlineKeyboardButton, InlineKeyboardMarkup
from telegram.constants import ParseMode

from .access import is_admin
from .config import settings
from .formatting import TELEGRAM_LIMIT, TypingAction, send_text
from .history import (
    assistant_message,
    get_history,
    prepare_history,
    tool_result_message,
)
from .providers import AIProvider
from .tools import ToolContext, tool_schemas

logger = logging.getLogger(__name__)

DENIED_RESULT = {"error": "Пользователь отклонил выполнение"}
UNAUTHORIZED_RESULT = {"error": "Инструменты доступны только авторизованным пользователям"}


def set_pending(context, user_id: int, calls: List[dict]) -> None:
    context.chat_data.setdefault('pending', {})[user_id] = {
        'calls': calls,
        'ts': time.time(),
    }


def take_pending(context, user_id: int) -> Optional[dict]:
    return context.chat_data.get('pending', {}).pop(user_id, None)


def peek_pending(context, user_id: int) -> Optional[dict]:
    return context.chat_data.get('pending', {}).get(user_id)


async def ask_confirmation(bot, chat_id: int, command: str) -> None:
    keyboard = InlineKeyboardMarkup([[
        InlineKeyboardButton("✅ Разрешить", callback_data="tool_confirm:yes"),
        InlineKeyboardButton("❌ Отменить", callback_data="tool_confirm:no"),
    ]])
    await bot.send_message(
        chat_id=chat_id,
        text=(
            "⚠️ Команда вне белого списка, требуется подтверждение:\n\n"
            f"<pre><code>{html.escape(command)}</code></pre>"
        ),
        parse_mode=ParseMode.HTML,
        reply_markup=keyboard,
    )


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
            await ask_confirmation(ctx.bot, ctx.chat_id, result["command"])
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


def current_choice(context) -> tuple:
    """The provider and model this user picked, or the startup defaults.

    Kept in user_data rather than bot_data so one person switching models does
    not switch them for everyone - and so the choice survives a restart.
    """
    return (
        context.user_data.get('provider') or context.bot_data['default_provider'],
        context.user_data.get('model') or context.bot_data['default_model'],
    )


async def run_turn(
    message, context, history: List[dict], user_id: int, chat_id: int
) -> None:
    """Drives the conversation until the model answers or the round limit hits."""
    providers: Dict[str, AIProvider] = context.bot_data['providers']
    provider_name, model = current_choice(context)
    if provider_name not in providers:  # a provider that failed to start today
        provider_name, model = context.bot_data['default_provider'], context.bot_data['default_model']
    tools = tool_schemas() if user_id in settings.authorized_users else None
    ctx = ToolContext(user_id=user_id, chat_id=chat_id, bot=context.bot)

    for _ in range(settings.max_tool_rounds):
        prepare_history(history)
        result, provider_name, model = await complete(
            providers, provider_name, model, history, tools
        )
        context.bot_data['tokens'] = context.bot_data.get('tokens', 0) + result.tokens

        if result.error:
            await message.reply_text(f"⚠️ {result.error}"[:TELEGRAM_LIMIT])
            return

        if result.tool_calls:
            history.append(assistant_message(
                result.text, provider_name, result.raw, result.tool_calls
            ))
            remaining = await execute_calls(result.tool_calls, history, ctx)
            if remaining is not None:
                set_pending(context, user_id, remaining)
                return
            continue

        history.append(assistant_message(result.text, provider_name, result.raw))
        await send_text(message, result.text)
        return

    await message.reply_text(
        f"⚠️ Достигнут лимит в {settings.max_tool_rounds} раундов вызова инструментов."
    )


async def resume_after_confirmation(
    message, context, user_id: int, chat_id: int, approved: bool
) -> None:
    """Continues a turn that stopped for a confirmation."""
    pending = take_pending(context, user_id)
    if not pending:
        return

    history = get_history(context, user_id)
    calls: List[dict] = pending['calls']
    ctx = ToolContext(user_id=user_id, chat_id=chat_id, bot=context.bot)

    if approved:
        logger.info('User %s approved %s', user_id, calls[0]["function"]["name"])
        # Only the head runs confirmed - the calls behind it were never shown.
        await execute_calls(calls[:1], history, ToolContext(
            user_id=user_id, chat_id=chat_id, bot=context.bot, confirmed=True,
        ))
        rest = calls[1:]
    else:
        logger.info('User %s denied %s', user_id, calls[0]["function"]["name"])
        # Every parked call still needs a result, or the next request is rejected.
        for call in calls:
            history.append(tool_result_message(call, DENIED_RESULT))
        rest = []

    async with TypingAction(context.bot, chat_id):
        if rest:
            remaining = await execute_calls(rest, history, ctx)
            if remaining is not None:
                set_pending(context, user_id, remaining)
                return
        await run_turn(message, context, history, user_id, chat_id)
