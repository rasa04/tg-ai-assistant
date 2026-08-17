"""Пульт (/pult): состояние мака одним сообщением, которое само обновляется.

Не веб-страница: Mini App внутри Telegram грузится только по публичному HTTPS,
то есть управление маком пришлось бы выставить в интернет через туннель. Здесь
того же добиваются кнопками под сообщением - работает отовсюду, наружу не торчит
ничего.

Owner-only, как и /lid: за кнопками громкость и сон хоста.
"""
import asyncio
import logging
import re

from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.error import BadRequest
from telegram.ext import ContextTypes

from ..tools.guards import is_owner
from ..tools.registry import ToolContext
from ..tools.shell import run_command
from . import lid

logger = logging.getLogger(__name__)

CALLBACK_PATTERN = r'^pult:'
VOLUME_STEP = 10

# Одна команда - весь аккумулятор: проценты, питание, остаток, износ, температура.
# Ключи перечислены поимённо не для красоты: в дампе есть строка BatteryData на
# несколько килобайт, а run_command отдаёт только последние 5000 символов - без
# фильтра голова с процентами отрезается и заряд читается как 0%.
BATTERY = (
    'ioreg -r -c AppleSmartBattery -w0 | grep -E '
    '\'"(CurrentCapacity|IsCharging|ExternalConnected|TimeRemaining|CycleCount'
    '|DesignCapacity|AppleRawMaxCapacity|Temperature|VirtualTemperature)" = \''
)
# Тоже одна: `output volume of (get volume settings)` не видит mute, и второй
# вызов osascript стоил бы ещё ~180мс - здесь дороже всего именно он.
VOLUME = "osascript -e 'get volume settings'"
LOAD = 'sysctl -n vm.loadavg hw.ncpu'

PAIR_RE = re.compile(r'"(\w+)" = (\w+)')
SETTINGS_RE = re.compile(r'(\w[\w ]*):(\w+)')
LOAD_RE = re.compile(r'\{ ([\d.]+) ')


async def read(command: str) -> str:
    result = await run_command(command, timeout=10)
    return result.get('stdout') or ''


def battery(raw: str) -> dict:
    """Percent, power source, minutes left, wear and temperature from one dump."""
    fields = dict(PAIR_RE.findall(raw))
    minutes = int(fields.get('TimeRemaining') or 0)
    design = int(fields.get('DesignCapacity') or 0)
    full = int(fields.get('AppleRawMaxCapacity') or 0)
    return {
        'percent': int(fields.get('CurrentCapacity') or 0),
        'charging': fields.get('IsCharging') == 'Yes',
        'plugged': fields.get('ExternalConnected') == 'Yes',
        # 65535 - это «пока считаю», а не 45 суток.
        'minutes': minutes if 0 < minutes < 65535 else None,
        # Пакетный датчик выше поверхностного и ближе к тому, что человек
        # называет температурой машины.
        'temp': int(fields.get('VirtualTemperature') or fields.get('Temperature') or 0) / 100,
        'health': round(100 * full / design) if design else None,
        'cycles': int(fields.get('CycleCount') or 0),
    }


def volume(raw: str) -> dict:
    fields = dict(SETTINGS_RE.findall(raw))
    return {
        'level': int(fields.get('output volume') or 0),
        'muted': fields.get('output muted') == 'true',
    }


def load(raw: str) -> dict:
    match = LOAD_RE.search(raw)
    cores = re.search(r'^(\d+)$', raw.strip().splitlines()[-1] if raw.strip() else '', re.M)
    return {
        'load': float(match.group(1)) if match else 0.0,
        'cores': int(cores.group(1)) if cores else 0,
    }


async def snapshot() -> dict:
    """Everything the screen shows, gathered in parallel - osascript is 180ms."""
    raw_battery, raw_volume, raw_load, awake = await asyncio.gather(
        read(BATTERY), read(VOLUME), read(LOAD), lid.current(),
    )
    return {
        **battery(raw_battery), 'volume': volume(raw_volume), **load(raw_load),
        'awake': awake,
    }


def bar(percent: int, width: int = 10) -> str:
    filled = max(0, min(width, round(percent / 100 * width)))
    return '█' * filled + '░' * (width - filled)


def text(snap: dict) -> str:
    power = '⚡ от сети' if snap['plugged'] else '🔋 от батареи'
    if snap['charging']:
        power = '⚡ заряжается'
    left = f", ещё {snap['minutes'] // 60}:{snap['minutes'] % 60:02d}" if snap['minutes'] else ''
    vol = snap['volume']
    sound = '🔇 выключен' if vol['muted'] else f"{bar(vol['level'])} {vol['level']}%"
    # Нагрузка сама по себе ничего не говорит: 8 на десяти ядрах - это половина.
    busy = round(100 * snap['load'] / snap['cores']) if snap['cores'] else 0

    return (
        f"<b>Пульт</b>\n\n"
        f"{bar(snap['percent'])} <b>{snap['percent']}%</b> · {power}{left}\n"
        f"🌡 {snap['temp']:.1f}°C · износ {snap['health']}% · {snap['cycles']} циклов\n"
        f"🔊 {sound}\n"
        f"📈 нагрузка {snap['load']:.1f} на {snap['cores']} ядер ({busy}%)\n"
        f"{'🧛 не заснёт с закрытой крышкой' if snap['awake'] else '😴 заснёт при закрытии крышки'}"
    )


def keyboard(snap: dict) -> InlineKeyboardMarkup:
    muted = snap['volume']['muted']
    return InlineKeyboardMarkup([
        [
            InlineKeyboardButton('🔉', callback_data='pult:vol:-'),
            InlineKeyboardButton('🔊', callback_data='pult:vol:+'),
            InlineKeyboardButton('🔈' if muted else '🔇', callback_data='pult:mute'),
        ],
        [
            InlineKeyboardButton(
                '😴 дать заснуть' if snap['awake'] else '🧛 не спать',
                callback_data='pult:lid',
            ),
            InlineKeyboardButton('🔄', callback_data='pult:refresh'),
        ],
        [InlineKeyboardButton('🔙 Меню', callback_data='menu:main')],
    ])


def owner(update: Update) -> bool:
    chat, user = update.effective_chat, update.effective_user
    return is_owner(ToolContext(
        user_id=user.id if user else None,
        chat_id=chat.id if chat else None,
    ))


async def set_volume(level: int) -> None:
    # Ставим не то, что попросили, а то, что влезает: osascript молча зажимает
    # выход за границы, и ползунок разъехался бы с машиной.
    level = max(0, min(100, level))
    await run_command(f"osascript -e 'set volume output volume {level}'", timeout=10)


async def show_pult(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if not owner(update):
        return
    snap = await snapshot()
    await update.message.reply_text(
        text(snap), reply_markup=keyboard(snap), parse_mode=ParseMode.HTML
    )


async def pult_callback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    if not owner(update):
        await query.answer("❌ Только владельцу, в личном чате", show_alert=True)
        return

    action = query.data.split(':', 1)[1]
    snap = await snapshot()

    if action.startswith('vol:'):
        step = VOLUME_STEP if action.endswith('+') else -VOLUME_STEP
        # Прибавлять к громкости при включённом mute бессмысленно, пока звук
        # не вернули: любое ненулевое значение снимает mute само.
        await set_volume(snap['volume']['level'] + step)
    elif action == 'mute':
        state = 'false' if snap['volume']['muted'] else 'true'
        await run_command(f"osascript -e 'set volume output muted {state}'", timeout=10)
    elif action == 'lid':
        error = await lid.switch(not snap['awake'])
        if error:
            await query.answer(error, show_alert=True)
            return

    fresh = await snapshot()
    try:
        await query.edit_message_text(
            text(fresh), reply_markup=keyboard(fresh), parse_mode=ParseMode.HTML
        )
    except BadRequest as exc:
        # «Обновить» на неизменившемся состоянии - обычное дело, а Telegram
        # считает это ошибкой. Остальные BadRequest всё же стоит увидеть.
        if 'not modified' not in str(exc).lower():
            raise
    await query.answer()
