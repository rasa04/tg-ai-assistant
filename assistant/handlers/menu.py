"""The button menu (/menu, and the keyboard /start hands over).

Everything the commands do, reachable by tapping: on a phone, `/stats` typed by
hand is the same feature with a worse door. The commands stay - they are
muscle memory, and a menu that replaces them would break every habit.

Screens edit the message they live in rather than sending new ones, so the
chat does not fill up with dead menus. Every screen carries a way back.
"""
import logging

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.ext import ContextTypes

from .. import state
from ..access import is_admin
from ..tools.guards import is_owner
from ..tools.registry import ToolContext
from . import commands, lid, models, pult
from ..providers.claude import EFFORTS

logger = logging.getLogger(__name__)

CALLBACK_PATTERN = r'^menu:'
BACK = InlineKeyboardButton('🔙 Меню', callback_data='menu:main')


def context_of(update: Update) -> ToolContext:
    chat, user = update.effective_chat, update.effective_user
    return ToolContext(
        user_id=user.id if user else None,
        chat_id=chat.id if chat else None,
    )


def main_keyboard(owner: bool) -> InlineKeyboardMarkup:
    rows = [[
        InlineKeyboardButton('🤖 Модель', callback_data='menu:model'),
        InlineKeyboardButton('🎚 Усилие', callback_data='menu:effort'),
    ]]
    if owner:
        rows.append([
            InlineKeyboardButton('🎛 Пульт', callback_data='menu:pult'),
            InlineKeyboardButton('🧛 Вампир', callback_data='menu:lid'),
        ])
    rows.append([
        InlineKeyboardButton('🧹 Очистить историю', callback_data='menu:reset'),
        InlineKeyboardButton('⏹ Прервать', callback_data='menu:cancel'),
    ])
    rows.append([InlineKeyboardButton('📊 Статистика', callback_data='menu:stats')])
    return InlineKeyboardMarkup(rows)


def title(context) -> str:
    provider_name, model = state.current_choice(context)
    effort = state.current_effort(context)
    return (
        f"🤖 {provider_name} · {model}"
        + (f" · усилие {effort}" if effort else "")
        + "\n\nЧто делаем?"
    )


def effort_keyboard(current: str) -> InlineKeyboardMarkup:
    rows = [[InlineKeyboardButton(
        f"{'✅ ' if level == current else ''}{level}",
        callback_data=f"menu:effort:{level}",
    ) for level in EFFORTS]]
    rows.append([
        InlineKeyboardButton(f"{'✅ ' if not current else ''}по умолчанию",
                             callback_data='menu:effort:'),
        BACK,
    ])
    return InlineKeyboardMarkup(rows)


async def show_menu(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_admin(update.effective_user.id):
        return
    await update.message.reply_text(
        title(context), reply_markup=main_keyboard(is_owner(context_of(update)))
    )


async def menu_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    ctx = context_of(update)
    if not is_admin(ctx.user_id):
        await query.answer("❌ Нет прав", show_alert=True)
        return

    action = query.data.split(':', 1)[1]
    # menu:effort:high - выбор, menu:effort - экран.
    if action.startswith('effort:'):
        state.remember_choice(context, effort=action.split(':', 1)[1])
        action = 'effort'
    owner = is_owner(ctx)

    if action == 'main':
        await query.edit_message_text(title(context), reply_markup=main_keyboard(owner))

    elif action == 'model':
        provider_name, model = state.current_choice(context)
        await query.edit_message_text(
            models.header(provider_name, model) + "Выберите провайдера:",
            reply_markup=models.provider_keyboard(context.bot_data['providers'], provider_name),
        )

    elif action in ('lid', 'pult') and not owner:
        # Этой кнопки у не-владельца нет, значит это старое сообщение или
        # чужой чат: отказ, а не «кнопка не работает».
        await query.answer("❌ Только владельцу, в личном чате", show_alert=True)
        return

    elif action == 'lid':
        text, keyboard = lid.screen(await lid.current())
        await query.edit_message_text(text, reply_markup=keyboard)

    elif action == 'pult':
        snap = await pult.snapshot()
        await query.edit_message_text(
            pult.text(snap), reply_markup=pult.keyboard(snap), parse_mode=ParseMode.HTML
        )

    elif action == 'reset':
        state.forget(context, ctx.user_id)
        await query.edit_message_text(
            "🧹 История диалога очищена.",
            reply_markup=InlineKeyboardMarkup([[BACK]]),
        )

    elif action == 'cancel':
        await query.edit_message_text(
            commands.cancel_turn(context, ctx.chat_id, ctx.user_id),
            reply_markup=InlineKeyboardMarkup([[BACK]]),
        )

    elif action == 'effort':
        effort = state.current_effort(context)
        await query.edit_message_text(
            "🎚 Глубина рассуждений\n\n"
            "Действует на провайдера anthropic по API.\n"
            "Остальные провайдеры этого не умеют и просто игнорируют.\n\n"
            f"Сейчас: {effort or 'по умолчанию провайдера'}",
            reply_markup=effort_keyboard(effort),
        )

    elif action == 'stats':
        await query.edit_message_text(
            commands.stats_text(context), reply_markup=InlineKeyboardMarkup([[BACK]])
        )

    else:
        # Кнопка из сообщения, которое старше текущей сборки - «Сессии Claude»
        # висят в чатах до сих пор. Молчаливое нажатие читается как поломка.
        await query.edit_message_text(
            "Этой кнопки больше нет. Откройте /menu заново.",
            reply_markup=InlineKeyboardMarkup([[BACK]]),
        )

    await query.answer()
