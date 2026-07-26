"""Turning model output into something Telegram will actually render.

Models emit Markdown no matter what the system prompt says, and raw `<` in
prose is enough for Telegram to reject a parse_mode=HTML message. Everything
here exists so that a send can never fail on formatting.
"""
import asyncio
import html
import logging
import re
from html.parser import HTMLParser
from typing import Optional

from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest

logger = logging.getLogger(__name__)

TELEGRAM_LIMIT = 4096

# The only tags Telegram accepts in parse_mode=HTML.
ALLOWED_TAGS = {
    'b', 'strong', 'i', 'em', 'u', 'ins', 's', 'strike', 'del',
    'span', 'tg-spoiler', 'tg-emoji', 'a', 'code', 'pre', 'blockquote',
}

_LANG_RE = re.compile(r'^language-[\w+.#-]+$')
_URL_RE = re.compile(r'^(https?|tg)://', re.I)


class TelegramHTMLSanitizer(HTMLParser):
    """Rewrites arbitrary markup into HTML Telegram accepts.

    Unsupported tags are dropped, text is escaped, and unbalanced tags are
    closed, so the output can never trigger a parse error.
    """

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.stack: list[str] = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in ('br', 'p'):
            self.out.append('\n')
            return
        if tag not in ALLOWED_TAGS:
            return

        extra = ''
        if tag == 'a':
            href = attrs.get('href') or ''
            if not _URL_RE.match(href):
                return
            extra = f' href="{html.escape(href, quote=True)}"'
        elif tag == 'span':
            if attrs.get('class') != 'tg-spoiler':
                return
            extra = ' class="tg-spoiler"'
        elif tag == 'tg-emoji':
            emoji_id = attrs.get('emoji-id') or ''
            if not emoji_id.isdigit():
                return
            extra = f' emoji-id="{emoji_id}"'
        elif tag == 'code':
            css_class = attrs.get('class') or ''
            if _LANG_RE.match(css_class):
                extra = f' class="{css_class}"'

        self.out.append(f'<{tag}{extra}>')
        self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        if tag in ('br', 'p'):
            self.out.append('\n')

    def handle_endtag(self, tag):
        if tag not in self.stack:
            return
        while self.stack:
            open_tag = self.stack.pop()
            self.out.append(f'</{open_tag}>')
            if open_tag == tag:
                break

    def handle_data(self, data):
        self.out.append(html.escape(data, quote=False))

    def result(self) -> str:
        self.close()
        tail = ''.join(f'</{tag}>' for tag in reversed(self.stack))
        self.stack.clear()
        return ''.join(self.out) + tail


_THINK_RE = re.compile(r'<think>.*?</think>\s*', re.S | re.I)
_FENCE_RE = re.compile(r'```([\w+.#-]*)\n?(.*?)```', re.S)
_INLINE_CODE_RE = re.compile(r'`([^`\n]+)`')
_BOLD_RE = re.compile(r'\*\*(.+?)\*\*', re.S)
_HEADING_RE = re.compile(r'^#{1,6}\s*(.+)$', re.M)
_PLACEHOLDER_RE = re.compile('\x00(\\d+)\x00')


def format_for_telegram(text: str) -> str:
    """Converts the Markdown models keep producing into Telegram-safe HTML.

    Code spans are pulled out first and reinserted after sanitising, so their
    contents are escaped rather than parsed as markup.
    """
    text = _THINK_RE.sub('', text or '').strip()
    blocks: list[str] = []

    def stash(rendered: str) -> str:
        blocks.append(rendered)
        return f'\x00{len(blocks) - 1}\x00'

    def fence(match: re.Match) -> str:
        lang, body = match.group(1), match.group(2)
        css_class = f' class="language-{lang}"' if lang else ''
        escaped = html.escape(body.rstrip(), quote=False)
        return stash(f'<pre><code{css_class}>{escaped}</code></pre>')

    def inline(match: re.Match) -> str:
        return stash(f'<code>{html.escape(match.group(1), quote=False)}</code>')

    text = _FENCE_RE.sub(fence, text)
    text = _INLINE_CODE_RE.sub(inline, text)
    text = _HEADING_RE.sub(r'<b>\1</b>', text)
    text = _BOLD_RE.sub(r'<b>\1</b>', text)

    parser = TelegramHTMLSanitizer()
    parser.feed(text)
    rendered = parser.result()

    return _PLACEHOLDER_RE.sub(lambda m: blocks[int(m.group(1))], rendered)


_TAG_TOKEN_RE = re.compile(r'(<[^>]+>)')
_TAG_NAME_RE = re.compile(r'<\s*(/?)\s*([a-zA-Z0-9-]+)')


def split_html(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    """Splits formatted HTML into chunks, reopening tags left open at a cut."""
    if len(text) <= limit:
        return [text] if text else []

    chunks: list[str] = []
    stack: list[str] = []
    current: list[str] = []
    size = 0

    def opened_prefix() -> str:
        return ''.join(stack)

    def closing_suffix() -> str:
        return ''.join(f'</{_TAG_NAME_RE.match(t).group(2)}>' for t in reversed(stack))

    def flush() -> None:
        nonlocal current, size
        if not current:
            return
        chunks.append(''.join(current) + closing_suffix())
        current = [opened_prefix()]
        size = len(current[0])

    for token in _TAG_TOKEN_RE.split(text):
        if not token:
            continue

        if token.startswith('<'):
            match = _TAG_NAME_RE.match(token)
            name = match.group(2) if match else ''
            if size + len(token) + len(closing_suffix()) > limit:
                flush()
            current.append(token)
            size += len(token)
            if match and name in ALLOWED_TAGS:
                if match.group(1):
                    if stack and _TAG_NAME_RE.match(stack[-1]).group(2) == name:
                        stack.pop()
                elif not token.endswith('/>'):
                    stack.append(token)
            continue

        for piece in re.split(r'(\s+)', token):
            if not piece:
                continue
            budget = limit - len(closing_suffix())
            while len(piece) > budget - len(opened_prefix()):
                room = budget - size
                if room > 0:
                    current.append(piece[:room])
                    size += room
                    piece = piece[room:]
                flush()
                budget = limit - len(closing_suffix())
            if size + len(piece) > budget:
                flush()
            current.append(piece)
            size += len(piece)

    tail = ''.join(current)
    if tail.strip():
        chunks.append(tail + closing_suffix())
    return chunks


def strip_tags(text: str) -> str:
    return html.unescape(re.sub(r'<[^>]+>', '', text))


async def send_text(message, text: str) -> None:
    """Sends model output, falling back to plain text if Telegram rejects it."""
    formatted = format_for_telegram(text)
    if not formatted.strip():
        formatted = '<i>(пустой ответ)</i>'

    for chunk in split_html(formatted):
        try:
            await message.reply_text(
                chunk, parse_mode=ParseMode.HTML, disable_web_page_preview=True
            )
        except BadRequest as exc:
            logger.warning('HTML send failed (%s), falling back to plain text', exc)
            plain = strip_tags(chunk)[:TELEGRAM_LIMIT]
            if plain.strip():
                await message.reply_text(plain, disable_web_page_preview=True)


class TypingAction:
    """Keeps the 'typing…' indicator alive while a turn is being processed."""

    REFRESH_SECONDS = 4

    def __init__(self, bot, chat_id: int):
        self._bot = bot
        self._chat_id = chat_id
        self._task: Optional[asyncio.Task] = None

    async def _loop(self) -> None:
        try:
            while True:
                await self._bot.send_chat_action(self._chat_id, ChatAction.TYPING)
                await asyncio.sleep(self.REFRESH_SECONDS)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug('Typing indicator stopped: %s', exc)

    async def __aenter__(self) -> "TypingAction":
        self._task = asyncio.create_task(self._loop())
        return self

    async def __aexit__(self, *exc_info) -> bool:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        return False
