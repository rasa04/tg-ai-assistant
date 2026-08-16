"""Vampire mode: the mac stops sleeping when the lid closes (/lid).

Closing the lid puts the mac to sleep, and with it the bot, the Wi-Fi and every
Claude Code session - so the switch that keeps them alive has to be reachable
from the phone, before the lid goes down.

Owner-only, like the session tools: this changes how the host behaves, and
`is_owner` already states who that is.
"""
import logging
import re

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import ContextTypes

from ..tools.guards import is_owner
from ..tools.registry import ToolContext
from ..tools.shell import run_command

logger = logging.getLogger(__name__)

CALLBACK_PATTERN = r'^lid:'

# Written as `disablesleep`, read back as `SleepDisabled`, and absent entirely
# when off - grepping for the name you just wrote finds nothing either way.
STATE_RE = re.compile(r'SleepDisabled\s+(\d)')

# Only the two spellings /etc/sudoers.d/pmset grants (see README). A wider rule
# would also hand over `pmset schedule shutdown`.
COMMANDS = {
    True: 'sudo -n pmset -a disablesleep 1',
    False: 'sudo -n pmset -a disablesleep 0',
}

NO_SUDO_HINT = (
    "❌ pmset просит пароль — правило sudo не установлено.\n"
    "Разовая настройка описана в README, раздел «Чтобы мак не заснул "
    "с закрытой крышкой»."
)


async def current() -> bool | None:
    """True when the mac stays awake with the lid shut, None if pmset failed."""
    result = await run_command('pmset -g', timeout=10)
    match = STATE_RE.search(result.get('stdout') or '')
    return bool(match and match.group(1) == '1') if result.get('returncode') == 0 else None


async def switch(on: bool) -> str | None:
    """Flips the setting; returns an error message for the user, or None."""
    result = await run_command(COMMANDS[on], timeout=15)
    if result.get('returncode') == 0:
        return None
    stderr = (result.get('stderr') or '') + (result.get('error') or '')
    logger.warning('pmset failed: %s', stderr.strip()[:200])
    return NO_SUDO_HINT if 'password is required' in stderr else f"❌ pmset: {stderr.strip()[:200]}"


def screen(on: bool | None) -> tuple[str, InlineKeyboardMarkup]:
    if on is None:
        text = "🧛 Не удалось прочитать состояние pmset."
    elif on:
        text = ("🧛 Вампир включён — крышку можно закрывать, мак не заснёт.\n\n"
                "Экран при этом гаснет и блокируется, но всё продолжает работать.\n"
                "После перезагрузки включать заново.")
    else:
        text = "🧛 Вампир выключен — мак заснёт при закрытии крышки, вместе с ботом и сессиями."
    return text, InlineKeyboardMarkup([
        [
            InlineKeyboardButton(f"{'✅ ' if on else ''}Не спать", callback_data='lid:1'),
            InlineKeyboardButton(f"{'✅ ' if on is False else ''}Спать", callback_data='lid:0'),
        ],
        # Литерал, а не импорт menu: экран крышки открывают и из меню, и командой,
        # а взаимный импорт двух хендлеров стоит дороже одной строки.
        [InlineKeyboardButton('🔙 Меню', callback_data='menu:main')],
    ])


def owner(update: Update) -> bool:
    chat = update.effective_chat
    user = update.effective_user
    return is_owner(ToolContext(
        user_id=user.id if user else None,
        chat_id=chat.id if chat else None,
    ))


async def show_lid_menu(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not owner(update):
        return
    text, keyboard = screen(await current())
    await update.message.reply_text(text, reply_markup=keyboard)


async def lid_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not owner(update):
        await query.answer("❌ Только владельцу, в личном чате", show_alert=True)
        return

    error = await switch(query.data == 'lid:1')
    if error:
        await query.answer(error, show_alert=True)
        return

    text, keyboard = screen(await current())
    await query.edit_message_text(text, reply_markup=keyboard)
    await query.answer("Готово")
