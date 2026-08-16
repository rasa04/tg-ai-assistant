"""Provider and model picker (/model).

Callback data carries the model's index rather than its name: Telegram caps
callback_data at 64 bytes and model ids are getting long.
"""
import logging
from typing import Dict, List

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import ContextTypes

from .. import state
from ..access import is_admin
from ..providers import AIProvider

logger = logging.getLogger(__name__)

CALLBACK_PATTERN = r'^(set_provider:|set_model:|back_to_providers)'


def header(provider: str, model: str) -> str:
    return f"🤖 Провайдер: {provider}\n📦 Модель: {model}\n\n"


def provider_keyboard(providers: Dict[str, AIProvider], current: str) -> InlineKeyboardMarkup:
    rows = [
        [InlineKeyboardButton(
            f"{'✅ ' if name == current else ''}{name}",
            callback_data=f"set_provider:{name}",
        )]
        for name in providers
    ]
    rows.append([InlineKeyboardButton('🔙 Меню', callback_data='menu:main')])
    return InlineKeyboardMarkup(rows)


def model_keyboard(models: List[str], current: str) -> InlineKeyboardMarkup:
    rows = [
        [InlineKeyboardButton(
            f"{'✅ ' if model == current else ''}{model}",
            callback_data=f"set_model:{index}",
        )]
        for index, model in enumerate(models)
    ]
    rows.append([InlineKeyboardButton("🔙 К провайдерам", callback_data="back_to_providers")])
    return InlineKeyboardMarkup(rows)


async def show_model_menu(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not is_admin(update.effective_user.id):
        return
    provider_name, model = state.current_choice(context)
    await update.message.reply_text(
        header(provider_name, model) + "Выберите провайдера:",
        reply_markup=provider_keyboard(context.bot_data['providers'], provider_name),
    )


async def model_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not is_admin(query.from_user.id):
        await query.answer("❌ Нет прав", show_alert=True)
        return

    providers: Dict[str, AIProvider] = context.bot_data['providers']
    data = query.data

    if data.startswith("set_provider:"):
        name = data.split(":", 1)[1]
        if name not in providers:
            await query.answer("❌ Провайдер не найден", show_alert=True)
            return
        provider = providers[name]
        models = await provider.list_models()
        state.remember_choice(context, name, provider.default_model, models)
        await query.edit_message_text(
            header(name, provider.default_model) + "Выберите модель:",
            reply_markup=model_keyboard(models, provider.default_model),
        )
        await query.answer(f"Провайдер: {name}")

    elif data.startswith("set_model:"):
        models = state.model_options(context)
        try:
            model = models[int(data.split(":", 1)[1])]
        except (ValueError, IndexError):
            await query.answer("❌ Список устарел, откройте /model заново", show_alert=True)
            return
        state.remember_choice(context, model=model)
        await query.edit_message_text(
            header(state.current_choice(context)[0], model) + "Выберите модель:",
            reply_markup=model_keyboard(models, model),
        )
        await query.answer(f"Модель: {model}")

    elif data == "back_to_providers":
        provider_name, model = state.current_choice(context)
        await query.edit_message_text(
            header(provider_name, model) + "Выберите провайдера:",
            reply_markup=provider_keyboard(providers, provider_name),
        )
        await query.answer()
