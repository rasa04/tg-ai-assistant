"""Running a turn and putting its result on the screen.

Both a fresh message and a resumed confirmation end here, so the rules for
delivering an answer - park the pending calls, count the tokens, draw the
buttons - live in one place instead of two.
"""
import html
import logging

from telegram import InlineKeyboardButton, InlineKeyboardMarkup
from telegram.constants import ParseMode

from .. import state
from ..access import is_admin
from ..agent import TurnResult, resume_turn, run_turn
from ..formatting import send_text
from ..prompts import system_prompt

logger = logging.getLogger(__name__)

CONFIRM_KEYBOARD = InlineKeyboardMarkup([[
    InlineKeyboardButton("✅ Разрешить", callback_data="tool_confirm:yes"),
    InlineKeyboardButton("❌ Отменить", callback_data="tool_confirm:no"),
]])


async def deliver(message, context, user_id: int, result: TurnResult) -> None:
    """Sends whatever the turn produced and stores what it left behind."""
    state.add_tokens(context, result.tokens)

    if result.confirm:
        state.set_pending(context, user_id, result.pending)
        await message.reply_text(
            "⚠️ Требуется подтверждение:\n\n"
            f"<pre><code>{html.escape(result.confirm)}</code></pre>",
            parse_mode=ParseMode.HTML,
            reply_markup=CONFIRM_KEYBOARD,
        )
        return

    await send_text(message, result.text)


async def take_turn(message, context, turn: dict, user_id: int) -> None:
    """Appends the user's turn and answers it, both under the lock.

    Appending outside it would let two quick messages stack their questions
    before either turn starts, and the first one would then answer both.
    """
    provider_name, model = state.current_choice(context)
    async with state.turn_lock(context, message.chat_id, user_id):
        history = state.get_history(context, user_id)
        if not history:
            history.append({
                "role": "system",
                "content": system_prompt(can_use_tools=is_admin(user_id)),
            })
        history.append(turn)
        result = await run_turn(
            history, context.bot_data['providers'], provider_name, model, user_id
        )
        await deliver(message, context, user_id, result)


async def resume(message, context, user_id: int, calls: list, approved: bool) -> None:
    provider_name, model = state.current_choice(context)
    async with state.turn_lock(context, message.chat_id, user_id):
        result = await resume_turn(
            state.get_history(context, user_id), calls, approved,
            context.bot_data['providers'], provider_name, model, user_id,
        )
        await deliver(message, context, user_id, result)
