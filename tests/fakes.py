"""Stand-ins for the Telegram side, shared by the handler tests.

The handlers only ever duck-type these objects, so a plain class with the
handful of attributes they touch is enough - and infinitely cheaper than
building real PTB objects with a live Bot behind them.
"""
import asyncio
from types import SimpleNamespace
from typing import Optional

from assistant.config import settings
from assistant.providers.base import ChatResult


class FakeBot:
    # PTB resolves both during Application.initialize() and exposes them
    # synchronously; the handlers read them the same way.
    def __init__(self, username: str = 'rickbot', member_status: str = 'member'):
        self.id = 42
        self.username = username
        self.member_status = member_status
        self.actions: list = []
        self.sent: list = []
        self.commands: Optional[list] = None

    async def send_chat_action(self, chat_id, action):
        self.actions.append((chat_id, action))

    async def send_message(self, chat_id, text, **kwargs):
        self.sent.append(text)

    async def get_chat_member(self, chat_id, user_id):
        if self.member_status == 'raise':
            raise RuntimeError('no such member')
        return SimpleNamespace(status=self.member_status)

    async def set_my_commands(self, commands):
        self.commands = commands


class FakeMessage:
    def __init__(self, text=None, *, caption=None, date=None, entities=None,
                 caption_entities=None, reply_to_message=None, voice=None,
                 photo=None, audio=None, chat_id: int = 1):
        self.text = text
        self.caption = caption
        self.date = date
        self.entities = entities or []
        self.caption_entities = caption_entities or []
        self.reply_to_message = reply_to_message
        self.voice, self.photo, self.audio = voice, photo or [], audio
        self.chat_id = chat_id
        self.replies: list[str] = []
        self.markup_cleared = False
        self.edits: list[str] = []
        self.markups: list = []  # клавиатура каждого ответа, по индексу replies

    async def reply_text(self, text, **kwargs):
        self.replies.append(text)
        self.markups.append(kwargs.get('reply_markup'))
        return self


class FakeUpdate:
    def __init__(self, message=None, user_id: int = 1, chat_id: int = 1,
                 callback_query=None):
        self.message = message
        self.effective_message = message
        self.effective_user = SimpleNamespace(id=user_id) if user_id else None
        self.effective_chat = SimpleNamespace(id=chat_id) if chat_id else None
        self.callback_query = callback_query


class FakeQuery:
    """A pressed inline button."""

    def __init__(self, data: str, user_id: int = 1, message=None):
        self.data = data
        self.from_user = SimpleNamespace(id=user_id)
        self.message = message or FakeMessage()
        self.answers: list = []
        self.edited: list[str] = []
        self.markups: list = []  # клавиатура каждой правки, по индексу edited
        self.markup_removed = False

    async def answer(self, text=None, show_alert=False):
        self.answers.append(text)

    async def edit_message_text(self, text, **kwargs):
        self.edited.append(text)
        self.markups.append(kwargs.get('reply_markup'))

    async def edit_message_reply_markup(self, reply_markup=None):
        self.markup_removed = reply_markup is None


class FakeProvider:
    """A provider that answers from a scripted queue."""

    name = 'fake'
    supports_tools = True

    def __init__(self, *results: ChatResult, default_model: str = 'm',
                 models: Optional[list] = None):
        self.results = list(results) or [ChatResult(text='ответ')]
        self.default_model = default_model
        self._models = models if models is not None else ['m', 'm2']
        self.closed = False
        self.invalidated = False
        self.efforts: list[str] = []  # усилие каждого хода, чтобы проверить проброс

    async def chat_completion(self, messages, model, tools=None, effort=""):
        self.efforts.append(effort)
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]

    async def list_models(self):
        return self._models

    def invalidate_models(self):
        self.invalidated = True

    async def close(self):
        self.closed = True


class FakeContext:
    """Enough of PTB's CallbackContext for the handlers."""

    def __init__(self, providers=None, bot=None, user_data=None, chat_data=None):
        providers = providers if providers is not None else {'fake': FakeProvider()}
        first = next(iter(providers), 'fake')
        self.bot = bot or FakeBot()
        self.user_data = user_data if user_data is not None else {}
        self.chat_data = chat_data if chat_data is not None else {}
        self.bot_data = {
            'providers': providers,
            'default_provider': first,
            'default_model': getattr(providers.get(first), 'default_model', 'm'),
        }
        self.error = None


class authorized:
    """Context manager making `user_id` an authorized user for the duration."""

    def __init__(self, *user_ids: int):
        self.user_ids = frozenset(user_ids)

    def __enter__(self):
        self.saved = settings.authorized_users
        object.__setattr__(settings, 'authorized_users', self.user_ids)
        return self

    def __exit__(self, *exc):
        object.__setattr__(settings, 'authorized_users', self.saved)
        return False


def run(coro):
    return asyncio.run(coro)
