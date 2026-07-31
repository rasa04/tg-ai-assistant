"""Plain command handlers."""
import logging

from telegram import Update
from telegram.ext import ContextTypes

from ..access import chat_cache, is_admin, rate_limit_buckets
from ..agent import current_choice
from ..config import settings

logger = logging.getLogger(__name__)

BOT_COMMANDS = [
    ('start', 'Информация о боте'),
    ('model', 'Выбрать провайдера и модель'),
    ('reset', 'Очистить историю диалога'),
    ('stats', 'Статистика'),
    ('reload', 'Сбросить кэши'),
]


async def log_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Runs before every command, in its own group, purely so the log shows
    them: the message handler skips commands, and silence there reads as if
    the update never arrived."""
    logger.info(
        'Command from %s in %s: %.40s',
        update.effective_user.id if update.effective_user else '?',
        update.effective_chat.id if update.effective_chat else '?',
        update.effective_message.text if update.effective_message else '',
    )


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    providers = ", ".join(context.bot_data['providers'])
    await update.message.reply_text(
        f"Привет! Я AI-ассистент. Провайдеры: {providers}.\n"
        f"Ваша модель: {current_choice(context)[1]}\n\n"
        "Понимаю текст, голосовые и фото.\n"
        "В группах отвечаю только при упоминании или реплае.\n"
        "/model — выбрать провайдера и модель\n"
        "/reset — очистить историю диалога\n"
        "/stats — статистика"
    )


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    context.chat_data.get('histories', {}).pop(user_id, None)
    context.chat_data.get('pending', {}).pop(user_id, None)
    await update.message.reply_text('История диалога очищена.')


async def stats(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_admin(update.effective_user.id):
        return
    allowed, denied = chat_cache.stats()
    histories = context.chat_data.get('histories', {})
    in_window = sum(len(bucket.timestamps) for bucket in rate_limit_buckets.values())
    provider_name, model = current_choice(context)
    await update.message.reply_text(
        f"📊 Статистика\n"
        f"• Провайдер: {provider_name}\n"
        f"• Модель: {model}\n"
        f"• Токенов с запуска: {context.bot_data.get('tokens', 0):,}\n"
        f"• Активных пользователей (rate limit): {len(rate_limit_buckets)}\n"
        f"• Запросов в текущем окне: {in_window}\n"
        f"• Кэш чатов: {allowed} разрешено / {denied} запрещено\n"
        f"• Диалогов в этом чате: {len(histories)}\n"
        f"• Лимит истории: {settings.max_history_messages} сообщений\n"
        f"• Rate limit: {settings.max_requests_per_window} "
        f"запросов / {settings.rate_limit_window}с"
    )


async def reload(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_admin(update.effective_user.id):
        return
    chat_cache.clear()
    for provider in context.bot_data['providers'].values():
        provider.invalidate_models()
    await update.message.reply_text('Кэш чатов и список моделей сброшены.')
