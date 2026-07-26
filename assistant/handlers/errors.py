"""Global error handler."""
import logging

from telegram import Update
from telegram.error import Conflict, NetworkError
from telegram.ext import ContextTypes

logger = logging.getLogger(__name__)


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    error = context.error

    # Both repeat on every poll; a full traceback each time just buries the log.
    if isinstance(error, Conflict):
        logger.error(
            'Another instance is polling with the same token - stop it, only one may run'
        )
        return
    if isinstance(error, NetworkError):
        logger.warning('Network error while polling: %s', error)
        return

    logger.error('Unhandled exception while processing update', exc_info=error)

    if isinstance(update, Update) and update.effective_message:
        try:
            await update.effective_message.reply_text(
                "⚠️ Внутренняя ошибка, посмотрите bot.log. Попробуйте ещё раз или /reset."
            )
        except Exception:
            logger.debug('Could not deliver the error notice to the user')
