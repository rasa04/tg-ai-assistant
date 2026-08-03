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

    # Everything that inspects the parked calls runs before the first await.
    # The keyboard is only cleared a round trip later, so users double-tap it
    # and both taps arrive as concurrent updates; a check that survives an
    # await let the loser reach a pending the winner had already consumed.
    pending = state.peek_pending(context, user_id)
    if not pending:
        refusal = "Нечего подтверждать"
    elif query.data.rsplit(":", 1)[-1] != pending.get('token'):
        # .get, not [], for the confirmations already in state.pkl from before
        # tokens existed: those have none, match nothing, and get refused.
        refusal = "Эта кнопка от другого запроса, он уже неактуален"
    elif is_expired(pending):
        state.take_pending(context, user_id)
        refusal = "Запрос устарел"
    else:
        refusal = ""

    if refusal:
        await query.answer(refusal, show_alert=True)
        return

    calls = state.take_pending(context, user_id)['calls']
    approved = query.data.split(":")[1] == "yes"

    await query.answer("Выполняю…" if approved else "Отменено")
    await query.edit_message_reply_markup(reply_markup=None)
    if not approved:
        await query.message.reply_text("Выполнение отменено.")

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

    # Consumed before the reply below: that await is enough for a button tap
    # racing this message to claim the same calls a second time.
    calls = state.take_pending(context, user_id)['calls']

    approved = word in CONFIRM_WORDS
    if not approved:
        await update.message.reply_text("Выполнение отменено.")

    await resume(update.message, context, user_id, calls, approved)
    return True
