"""Vampire mode: the mac stops sleeping when the lid closes (/lid).

Closing the lid puts the mac to sleep, and with it the bot and the Wi-Fi - so
the switch that keeps them alive has to be reachable from the phone, before the
lid goes down.

Owner-only: this changes how the host behaves, and `is_owner` already states
who that is.
"""
import logging
import re

from ..tools.shell import run_command

logger = logging.getLogger(__name__)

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


