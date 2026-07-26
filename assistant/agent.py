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

from .config import settings
from .formatting import TELEGRAM_LIMIT, TypingAction, send_text
from .history import (
    assistant_message,
    get_history,
    prepare_history,
    tool_result_message,
)
from .providers import AIProvider
from .tools import ToolContext, execute_tool, tool_schemas

logger = logging.getLogger(__name__)

DENIED_RESULT = {"error": "Пользователь отклонил выполнение"}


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


async def run_turn(
    message, context, history: List[dict], user_id: int, chat_id: int
) -> None:
    """Drives the conversation until the model answers or the round limit hits."""
    providers: Dict[str, AIProvider] = context.bot_data['providers']
    provider_name = context.bot_data['current_provider']
    provider = providers[provider_name]
    model = context.bot_data['current_model']
    tools = tool_schemas() if user_id in settings.authorized_users else None
    ctx = ToolContext(user_id=user_id, chat_id=chat_id, bot=context.bot)

    for _ in range(settings.max_tool_rounds):
        prepare_history(history)
        result = await provider.chat_completion(history, model, tools)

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
        head = calls[0]
        try:
            args = json.loads(head["function"]["arguments"] or "{}")
        except json.JSONDecodeError:
            args = {}
        logger.info('User %s approved %s(%s)', user_id, head["function"]["name"], args)
        result = await execute_tool(
            head["function"]["name"], args,
            ToolContext(user_id=user_id, chat_id=chat_id, bot=context.bot, confirmed=True),
        )
        history.append(tool_result_message(head, result))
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
