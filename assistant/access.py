"""Who may talk to the bot, and how often."""
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Optional

from telegram.constants import ChatMemberStatus

from .config import settings

logger = logging.getLogger(__name__)


def is_admin(user_id: int) -> bool:
    """Authorized users are also the only ones who get local tools."""
    return user_id in settings.authorized_users


@dataclass
class RateLimitBucket:
    timestamps: list[float] = field(default_factory=list)

    def allow(self) -> bool:
        now = time.time()
        window = settings.rate_limit_window
        self.timestamps = [t for t in self.timestamps if now - t < window]
        if len(self.timestamps) >= settings.max_requests_per_window:
            return False
        self.timestamps.append(now)
        return True


class ChatCache:
    """Remembers whether a chat is allowed, so group membership is not
    re-checked against the Telegram API on every message."""

    def __init__(self, ttl: Optional[int] = None):
        self._cache: Dict[int, tuple[bool, float]] = {}
        self._ttl = ttl if ttl is not None else settings.chat_cache_ttl

    def get(self, chat_id: int) -> Optional[bool]:
        entry = self._cache.get(chat_id)
        if entry is None:
            return None
        allowed, timestamp = entry
        if time.time() - timestamp < self._ttl:
            return allowed
        del self._cache[chat_id]
        return None

    def set(self, chat_id: int, allowed: bool) -> None:
        self._cache[chat_id] = (allowed, time.time())

    def clear(self) -> None:
        self._cache.clear()

    def stats(self) -> tuple[int, int]:
        allowed = sum(1 for value, _ in self._cache.values() if value)
        return allowed, len(self._cache) - allowed


chat_cache = ChatCache()
rate_limit_buckets: Dict[int, RateLimitBucket] = defaultdict(RateLimitBucket)


def prune_rate_limits() -> None:
    """Drops buckets that have gone quiet so the dict cannot grow forever."""
    now = time.time()
    stale = [
        user_id for user_id, bucket in rate_limit_buckets.items()
        if not bucket.timestamps
        or now - bucket.timestamps[-1] > settings.rate_limit_window * 10
    ]
    for user_id in stale:
        del rate_limit_buckets[user_id]


async def chat_is_allowed(chat_id: int, bot, sender_id: Optional[int] = None) -> bool:
    """A chat is allowed if an authorized user is in it.

    That deliberately lets a whole group talk to the bot once one of its
    members is authorized; only tool access stays tied to the individual.
    """
    if sender_id in settings.authorized_users or chat_id in settings.authorized_users:
        return True

    cached = chat_cache.get(chat_id)
    if cached is not None:
        return cached

    for user_id in settings.authorized_users:
        try:
            member = await bot.get_chat_member(chat_id, user_id)
        except Exception:
            continue
        if member.status not in (ChatMemberStatus.LEFT, ChatMemberStatus.BANNED):
            chat_cache.set(chat_id, True)
            return True

    chat_cache.set(chat_id, False)
    return False
