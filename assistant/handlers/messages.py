"""The main text message handler."""
import asyncio
import logging
from datetime import datetime

from telegram import Update
from telegram.ext import ContextTypes

from .. import state
from . import commands
from ..access import chat_is_allowed, prune_rate_limits, rate_limit_buckets
from ..config import settings
from ..formatting import TypingAction
from .confirm import handle_text_confirmation
from .media import media_to_message
from .turn import take_turn

logger = logging.getLogger(__name__)


def is_addressed(update: Update, context: ContextTypes.DEFAULT_TYPE) -> bool:
    """In groups the bot only answers on mention or reply to its own message."""
    message = update.message
    # PTB fetched and cached this during Application.initialize(); asking the
    # API again per process was a round trip for something already in hand.
    bot_id, username = context.bot.id, (context.bot.username or '').lower()

    if message.reply_to_message and message.reply_to_message.from_user:
        if message.reply_to_message.from_user.id == bot_id:
            return True

    # A photo carries its mention in the caption, not in text.
    body = message.text or message.caption or ''
    for entity in message.entities or message.caption_entities or []:
        if entity.type == "mention":
            mention = body[entity.offset:entity.offset + entity.length]
            if mention.lstrip('@').lower() == username:
                return True
        elif entity.type == "text_mention" and entity.user and entity.user.id == bot_id:
            return True

    logger.info('Message in chat %s is not addressed to the bot', update.effective_chat.id)
    return False


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    message = update.message
    if not message or not update.effective_user:
        return

    # After a restart Telegram redelivers the backlog; answering hours-old
    # questions is worse than staying quiet.
    if message.date:
        age = (datetime.now(message.date.tzinfo) - message.date).total_seconds()
        if age > settings.max_message_age:
            logger.info('Skipping stale message (age %.0fs)', age)
            return

    chat_id = update.effective_chat.id
    user_id = update.effective_user.id
    text = (message.text or message.caption or '').strip()

    logger.info('Message from %s in %s: %.60s', user_id, chat_id, text)

    if not await chat_is_allowed(chat_id, context.bot, user_id):
        logger.info('Chat %s not allowed for user %s', chat_id, user_id)
        return

    # Checked before the rate limit: group chatter aimed at other people must
    # not burn through the sender's quota. And before the confirmation, because
    # confirming is the most privileged thing the bot does: "да" and "ок" are
    # ordinary group filler aimed at humans, and one of them used to run a
    # parked shell command from a message never addressed to the bot.
    if chat_id != user_id and not is_addressed(update, context):
        return

    if await handle_text_confirmation(update, context, user_id):
        return

    # Новое сообщение отменяет предыдущий ход, а не встаёт за ним в очередь:
    # уточняют обычно потому, что бот пошёл не туда, и ждать чужой ответ по
    # полторы минуты незачем. Ниже подтверждения - «да» не должно ничего рвать.
    if commands.cancel_turn(context, chat_id, user_id) == commands.CANCELLED:
        await message.reply_text('⏹ Прервал предыдущий запрос.')

    if not rate_limit_buckets[user_id].allow():
        logger.warning('Rate limit exceeded for user %s', user_id)
        await message.reply_text("Слишком много запросов. Попробуйте позже.")
        return
    prune_rate_limits()
    state.prune_histories(context)

    async with TypingAction(context.bot, chat_id):
        # Downloading and reading an attachment costs a request, so it happens
        # only once the message has earned one.
        turn = await media_to_message(message, context.bot_data['providers'])
        if turn is None and text:
            turn = {"role": "user", "content": text}
        if turn is None:
            return

        try:
            # take_turn parks itself for /cancel once it holds the lock - not
            # here, where a turn still queued behind another would register as
            # the cancellable one.
            await take_turn(message, context, turn, user_id)
        except asyncio.CancelledError:
            # /cancel, not a crash: leave quietly, the user already got a reply.
            logger.info('Turn for %s cancelled', user_id)
            raise
