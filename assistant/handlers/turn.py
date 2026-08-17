"""Running a turn and putting its result on the screen.

Both a fresh message and a resumed confirmation end here, so the rules for
delivering an answer - park the pending calls, count the tokens, draw the
buttons - live in one place instead of two.
"""
import asyncio
import html
import logging
import time

from telegram import InlineKeyboardButton, InlineKeyboardMarkup
from telegram.constants import ParseMode

from .. import state
from ..access import is_admin
from ..agent import TurnResult, resume_turn, run_turn
from ..formatting import send_text
from ..prompts import system_prompt

logger = logging.getLogger(__name__)


def confirm_keyboard(token: str) -> InlineKeyboardMarkup:
    """Buttons that carry the token of the prompt they belong to.

    An abandoned ⚠️ card keeps its keyboard on screen - only the card actually
    answered gets stripped - so without the token a tap on an old one approves
    whatever is parked at press time, not the command it shows.
    """
    return InlineKeyboardMarkup([[
        InlineKeyboardButton("✅ Разрешить", callback_data=f"tool_confirm:yes:{token}"),
        InlineKeyboardButton("❌ Отменить", callback_data=f"tool_confirm:no:{token}"),
    ]])


async def deliver(message, context, user_id: int, result: TurnResult) -> None:
    """Sends whatever the turn produced and stores what it left behind."""
    state.add_tokens(context, result.tokens)

    if result.confirm:
        token = f"{time.time_ns():x}"
        # Parked only once the card is on screen. reply_text can fail - a long
        # model-authored command overruns Telegram's 4096 - and parking first
        # left a live confirmation with nothing on screen describing it, which
        # a later "да" would then run blind.
        await message.reply_text(
            "⚠️ Требуется подтверждение:\n\n"
            f"<pre><code>{html.escape(result.confirm)}</code></pre>",
            parse_mode=ParseMode.HTML,
            reply_markup=confirm_keyboard(token),
        )
        state.set_pending(context, user_id, result.pending, token)
        return

    await send_text(message, result.text)


async def take_turn(message, context, turn: dict, user_id: int) -> None:
    """Answers one message, with everything that touches this dialogue inside
    the lock.

    Appending outside it would let two quick messages stack their questions
    before either turn starts, and the first would answer both. Clearing the
    stale confirmation outside it was worse: the clear ran before an older,
    still-running turn had parked its calls, so it cleared nothing.
    """
    provider_name, model = state.current_choice(context)
    async with state.turn_lock(context, message.chat_id, user_id):
        # Anything other than a yes means the moment has passed: without this
        # the parked call lives for confirmation_ttl, and a casual "да" minutes
        # later runs a command nobody remembers asking for.
        state.take_pending(context, user_id)

        history = state.get_history(context, user_id)
        # Rebuilt every turn rather than seeded once: the prompt is a function
        # of the tool registry and of who is authorized, and a history pickled
        # to disk outlives both. run_turn already recomputes the tool schemas
        # this way, and the two halves must agree.
        system = {
            "role": "system",
            "content": system_prompt(can_use_tools=is_admin(user_id)),
        }
        if history and history[0].get("role") == "system":
            history[0] = system
        else:
            history.insert(0, system)
        # Куда откатить историю, если ход прервут: со следующего сообщения это
        # штатный путь, а не аварийный. Оборванный ход оставляет вопрос без
        # ответа, а успевший позвать инструмент - ещё и tool_call без
        # результата, на котором следующий запрос отвергается целиком.
        mark = len(history)
        history.append(turn)

        state.park_task(context, message.chat_id, user_id, asyncio.current_task())
        try:
            result = await run_turn(
                history, context.bot_data['providers'], provider_name, model, user_id,
                message.chat_id, effort=state.current_effort(context),
            )
            await deliver(message, context, user_id, result)
        except asyncio.CancelledError:
            del history[mark:]
            raise
        finally:
            state.take_task(context, message.chat_id, user_id)


async def resume(message, context, user_id: int, calls: list, approved: bool) -> None:
    """Continues a confirmed turn - the longest thing the bot does, so it parks
    itself for /cancel exactly like a fresh one."""
    provider_name, model = state.current_choice(context)
    async with state.turn_lock(context, message.chat_id, user_id):
        state.park_task(context, message.chat_id, user_id, asyncio.current_task())
        try:
            result = await resume_turn(
                state.get_history(context, user_id), calls, approved,
                context.bot_data['providers'], provider_name, model, user_id,
                message.chat_id, effort=state.current_effort(context),
            )
            await deliver(message, context, user_id, result)
        finally:
            state.take_task(context, message.chat_id, user_id)
