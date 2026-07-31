"""Tool confirmation: inline buttons, or a plain yes/no reply."""
import logging
import time

from telegram import Update
from telegram.ext import ContextTypes

from ..agent import peek_pending, resume_after_confirmation
from ..config import settings

logger = logging.getLogger(__name__)

CALLBACK_PATTERN = r'^tool_confirm:'

CONFIRM_WORDS = {'разрешаю', 'можно', 'да', 'yes', 'ok', 'ок', 'давай'}
DENY_WORDS = {'нет', 'нельзя', 'отмена', 'cancel', 'no', 'стоп'}


def is_expired(pending: dict) -> bool:
    return time.time() - pending['ts'] > settings.confirmation_ttl


async def confirm_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    user_id = query.from_user.id
    chat_id = query.message.chat_id

    pending = peek_pending(context, user_id)
    if not pending:
        await query.answer("Нечего подтверждать", show_alert=True)
        return
    if is_expired(pending):
        context.chat_data['pending'].pop(user_id, None)
        await query.answer("Запрос устарел", show_alert=True)
        return

    approved = query.data.endswith(":yes")
    await query.answer("Выполняю…" if approved else "Отменено")
    await query.edit_message_reply_markup(reply_markup=None)
    if not approved:
        await query.message.reply_text("Выполнение отменено.")

    await resume_after_confirmation(query.message, context, user_id, chat_id, approved)


async def handle_text_confirmation(
    update: Update, context: ContextTypes.DEFAULT_TYPE, user_id: int, chat_id: int
) -> bool:
    """Answers a pending confirmation typed as text. True if it was consumed."""
    pending = peek_pending(context, user_id)
    if not pending:
        return False

    if is_expired(pending):
        context.chat_data['pending'].pop(user_id, None)
        return False

    # A voice message or photo has no text to say yes with.
    word = (update.message.text or '').strip().lower()
    if word not in CONFIRM_WORDS and word not in DENY_WORDS:
        return False

    approved = word in CONFIRM_WORDS
    if not approved:
        await update.message.reply_text("Выполнение отменено.")
    await resume_after_confirmation(update.message, context, user_id, chat_id, approved)
    return True
