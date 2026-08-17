"""Plain command handlers."""
import logging
import time

from telegram import Update
from telegram.ext import ContextTypes

from .. import state
from ..access import chat_cache, is_admin, rate_limit_buckets
from ..config import settings
from ..tools.guards import is_owner
from . import menu

logger = logging.getLogger(__name__)

BOT_COMMANDS = [
    ('start', 'Информация о боте'),
    ('menu', 'Меню с кнопками'),
    ('model', 'Выбрать провайдера и модель'),
    ('reset', 'Очистить историю диалога'),
    ('cancel', 'Прервать текущий запрос'),
    ('pult', 'Состояние мака: заряд, температура, звук'),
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
        f"Ваша модель: {state.current_choice(context)[1]}\n\n"
        "Понимаю текст, голосовые и фото.\n"
        "В группах отвечаю только при упоминании или реплае.\n\n"
        "Всё остальное — кнопками ниже, команды никуда не делись.",
        reply_markup=menu.main_keyboard(is_owner(menu.context_of(update))),
    )


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user_id = update.effective_user.id
    state.forget(context, user_id)
    await update.message.reply_text('История диалога очищена.')


def limits_line(context) -> str:
    """Reports any provider currently sitting out a rate-limit window.

    Claude's subscription auth answers 429 with a retry-after covering the rest
    of its window, so this is where an exhausted quota becomes visible instead
    of just failing the next message.
    """
    waiting = [
        f"{name} ещё {round((provider.limit_resets_at - time.time()) / 60)} мин"
        for name, provider in context.bot_data['providers'].items()
        if getattr(provider, 'limit_resets_at', 0) > time.time()
    ]
    return f"• Лимит исчерпан: {', '.join(waiting)}\n" if waiting else ""


CANCELLED = 'Прервано.'
NOTHING_TO_CANCEL = 'Нечего прерывать.'


def cancel_turn(context, chat_id: int, user_id: int) -> str:
    """Interrupts a turn in flight - a model call can take a minute and a half."""
    state.take_pending(context, user_id)
    task = state.take_task(context, chat_id, user_id)

    if task is None or task.done():
        return NOTHING_TO_CANCEL

    task.cancel()
    logger.info('User %s cancelled their turn', user_id)
    return CANCELLED


async def cancel(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        cancel_turn(context, update.effective_chat.id, update.effective_user.id)
    )


def stats_text(context) -> str:
    """Shared with the menu button, which edits a message instead of sending one."""
    allowed, denied = chat_cache.stats()
    histories = context.chat_data.get('histories', {})
    in_window = sum(len(bucket.timestamps) for bucket in rate_limit_buckets.values())
    provider_name, model = state.current_choice(context)
    return (
        f"📊 Статистика\n"
        f"• Провайдер: {provider_name}\n"
        f"• Модель: {model}\n"
        f"• Токенов с запуска: {state.total_tokens(context):,}\n"
        f"• Активных пользователей (rate limit): {len(rate_limit_buckets)}\n"
        f"• Запросов в текущем окне: {in_window}\n"
        f"• Кэш чатов: {allowed} разрешено / {denied} запрещено\n"
        f"{limits_line(context)}"
        f"• Диалогов в этом чате: {len(histories)}\n"
        f"• Лимит истории: {settings.max_history_messages} сообщений\n"
        f"• Rate limit: {settings.max_requests_per_window} "
        f"запросов / {settings.rate_limit_window}с"
    )


async def stats(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_admin(update.effective_user.id):
        return
    await update.message.reply_text(stats_text(context))


async def reload(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_admin(update.effective_user.id):
        return
    chat_cache.clear()
    for provider in context.bot_data['providers'].values():
        provider.invalidate_models()
    await update.message.reply_text('Кэш чатов и список моделей сброшены.')
