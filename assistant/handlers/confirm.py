"""Tool confirmation: inline buttons, or a plain yes/no reply."""
import logging
import time

from telegram import Update
from telegram.ext import ContextTypes

from .. import state
from ..config import settings
from .turn import resume

logger = logging.getLogger(__name__)

CALLBACK_PATTERN = r'^tool_confirm:'

CONFIRM_WORDS = {'разрешаю', 'можно', 'да', 'yes', 'ok', 'ок', 'давай'}
DENY_WORDS = {'нет', 'нельзя', 'отмена', 'cancel', 'no', 'стоп'}


def is_expired(pending: dict) -> bool:
    return time.time() - pending['ts'] > settings.confirmation_ttl


async def confirm_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    user_id = query.from_user.id

    pending = state.peek_pending(context, user_id)
    if not pending:
        await query.answer("Нечего подтверждать", show_alert=True)
        return
    if is_expired(pending):
        state.take_pending(context, user_id)
        await query.answer("Запрос устарел", show_alert=True)
        return

    approved = query.data.endswith(":yes")
    await query.answer("Выполняю…" if approved else "Отменено")
    await query.edit_message_reply_markup(reply_markup=None)
    if not approved:
        await query.message.reply_text("Выполнение отменено.")

    calls = state.take_pending(context, user_id)['calls']
    await resume(query.message, context, user_id, calls, approved)


async def handle_text_confirmation(
    update: Update, context: ContextTypes.DEFAULT_TYPE, user_id: int
) -> bool:
    """Answers a pending confirmation typed as text. True if it was consumed."""
    pending = state.peek_pending(context, user_id)
    if not pending:
        return False

    if is_expired(pending):
        state.take_pending(context, user_id)
        return False

    # A voice message or photo has no text to say yes with.
    word = (update.message.text or '').strip().lower()
    if word not in CONFIRM_WORDS and word not in DENY_WORDS:
        return False

    approved = word in CONFIRM_WORDS
    if not approved:
        await update.message.reply_text("Выполнение отменено.")

    calls = state.take_pending(context, user_id)['calls']
    await resume(update.message, context, user_id, calls, approved)
    return True
