"""Where conversation state lives.

PTB hands out three dicts and the difference between them matters:

    chat_data['histories'][user_id]   dialogue                    persisted
    chat_data['pending'][user_id]     calls waiting for a yes      persisted
    chat_data['seen'][user_id]        last activity, for pruning   persisted
    user_data['provider'|'model']     personal pick                persisted
    user_data['model_options']        list behind the /model menu  persisted
    bot_data['providers']             live clients                 never
    bot_data['tasks'][chat, user]     the running turn             never
    bot_data['locks'][chat, user]     one turn at a time           never
    bot_data['tokens']                counter since startup        never

Everything under bot_data is unpicklable by nature - a socket, an asyncio
Task - which is why persistence is configured to skip it. Reach for these
functions instead of the raw dicts, and that rule stays in one place.
"""
import asyncio
import time
from typing import Any, List, Optional

from .config import settings


def get_history(context, user_id: int) -> List[dict]:
    """History is scoped to (chat, user) so it never leaks between chats."""
    context.chat_data.setdefault('seen', {})[user_id] = time.time()
    return context.chat_data.setdefault('histories', {}).setdefault(user_id, [])


def forget(context, user_id: int) -> None:
    """Drops everything tied to one dialogue - what /reset does."""
    for key in ('histories', 'pending', 'seen'):
        context.chat_data.get(key, {}).pop(user_id, None)


def prune_histories(context) -> None:
    """Drops dialogues nobody touched in a while.

    A group keeps one history per member, each up to max_history_chars, and
    all of it is pickled to disk every minute - without this it only grows.
    """
    seen = context.chat_data.get('seen', {})
    now = time.time()
    for user_id in [u for u, ts in seen.items() if now - ts > settings.history_ttl]:
        forget(context, user_id)


def set_pending(context, user_id: int, calls: List[dict], token: str) -> None:
    """Parks tool calls waiting for a yes.

    `token` names the prompt these calls were drawn for. Only one set is parked
    per user, so without it the ✅ on an older, superseded card would approve
    whatever is parked when it is finally tapped - a different command from the
    one printed on that message.
    """
    context.chat_data.setdefault('pending', {})[user_id] = {
        'calls': calls,
        'ts': time.time(),
        'token': token,
    }


def take_pending(context, user_id: int) -> Optional[dict]:
    return context.chat_data.get('pending', {}).pop(user_id, None)


def peek_pending(context, user_id: int) -> Optional[dict]:
    return context.chat_data.get('pending', {}).get(user_id)


def current_choice(context) -> tuple:
    """The provider and model this user picked, or the startup defaults.

    Kept in user_data rather than bot_data so one person switching models does
    not switch them for everyone - and so the choice survives a restart. A pick
    that persisted from a day when its provider had a working key falls back to
    the default rather than stranding the user on a provider that is not up.
    """
    provider = context.user_data.get('provider')
    model = context.user_data.get('model')
    if provider not in context.bot_data.get('providers', {}):
        provider, model = None, None
    return (
        provider or context.bot_data['default_provider'],
        model or context.bot_data['default_model'],
    )


def current_effort(context) -> str:
    """Thinking depth this user picked; '' means the provider's own default."""
    return context.user_data.get('effort') or ''


def remember_choice(
    context, provider: Optional[str] = None, model: Optional[str] = None,
    options: Optional[List[str]] = None, effort: Optional[str] = None,
) -> None:
    if provider is not None:
        context.user_data['provider'] = provider
    if model is not None:
        context.user_data['model'] = model
    if options is not None:
        context.user_data['model_options'] = options
    if effort is not None:
        context.user_data['effort'] = effort


def model_options(context) -> List[str]:
    return context.user_data.get('model_options') or []


def turn_lock(context, chat_id: int, user_id: int) -> asyncio.Lock:
    """Serialises one dialogue's turns.

    Updates run concurrently, so two quick messages would otherwise drive two
    turns through the same history list and interleave their tool blocks -
    leaving tool calls whose results belong to the other turn. Lives in
    bot_data because a Lock cannot be pickled.
    """
    # ponytail: never evicted - a Lock per (chat, user) is tiny and the dict
    # dies with the process. Prune alongside histories if it ever shows up.
    return context.bot_data.setdefault('locks', {}).setdefault(
        (chat_id, user_id), asyncio.Lock()
    )


def park_task(context, chat_id: int, user_id: int, task: Any) -> None:
    """Remembers the turn in flight so /cancel can interrupt it.

    Keyed like the lock, and parked only once that lock is held. On user_id
    alone a second message overwrote the entry of the turn still running, so
    /cancel killed the one merely queued and let the live one finish; and the
    same person talking in a DM and in a group shared a single slot.
    """
    context.bot_data.setdefault('tasks', {})[(chat_id, user_id)] = task


def take_task(context, chat_id: int, user_id: int) -> Any:
    return context.bot_data.get('tasks', {}).pop((chat_id, user_id), None)


def add_tokens(context, tokens: int) -> None:
    context.bot_data['tokens'] = context.bot_data.get('tokens', 0) + tokens


def total_tokens(context) -> int:
    return context.bot_data.get('tokens', 0)
