"""Safety checks shared by the tools.

This layer does not sandbox the host - it makes dangerous actions visible and
puts a human in front of them. Anything not provably read-only is routed
through a confirmation prompt rather than blocked outright.
"""
import re
from pathlib import Path

from ..config import PACKAGE_DIR, PROJECT_ROOT

# Read-only diagnostics that may run without asking. Anything that can write,
# install, deploy or execute arbitrary code is deliberately absent: it still
# works, it just needs the user to approve it first.
#
# `find` is absent on purpose: `find . -delete` and `find . -exec rm {} +`
# contain no shell control operator, so they would sail through the checks
# below on the strength of the first token alone.
ALLOWED_COMMANDS = {
    'ps', 'df', 'du', 'free', 'uptime', 'whoami', 'id', 'pwd', 'ls', 'cat',
    'head', 'tail', 'grep', 'wc', 'stat', 'file', 'date', 'cal',
    'which', 'uname', 'hostname', 'sw_vers', 'system_profiler', 'sysctl',
    'vm_stat', 'pmset', 'ioreg', 'lscpu', 'lsblk', 'lsmem', 'ip', 'ifconfig',
    'ss', 'netstat', 'ping', 'dig', 'nslookup', 'host',
}

# Chaining, redirection, substitution and variable expansion all defeat a
# first-token whitelist ("ls; rm -rf ~" starts with ls), so any of them forces
# the confirmation path. `$VAR` is included because `echo $CEREBRAS_API_KEY`
# would otherwise print a live credential into the chat.
SHELL_CONTROL_RE = re.compile(r'[;&|<>`\n]|\$[\w{(]')

# Secrets the file tools refuse to touch, and which force confirmation when
# they show up in a shell command.
SENSITIVE_RE = re.compile(
    r'(?:^|[\s/\\\'"=])\.(?:env|ssh|aws|gnupg|netrc|npmrc|pypirc|git-credentials)\b'
    r'|\bid_(?:rsa|ed25519|ecdsa)\b'
    r'|\.(?:pem|key|p12|pfx|keychain)\b'
    r'|(?:^|[\W_])(?:credentials?|secrets?|passwd|password)(?:[\W_]|$)',
    re.I,
)

# File tools stay inside these roots. Deliberately not Path.cwd(): the reach of
# the file tools would then depend on where the bot happened to be started.
ALLOWED_BASE_PATHS = [
    PROJECT_ROOT,
    Path.home() / 'lab',
    Path('/tmp'),
]

# The bot must not be able to rewrite its own code or configuration.
PROTECTED_FOR_WRITING = [PACKAGE_DIR, PROJECT_ROOT / '.env']


def is_command_allowed(command: str) -> bool:
    """True only for a bare read-only command with no shell control operators."""
    command = (command or '').strip()
    if not command or SHELL_CONTROL_RE.search(command):
        return False
    if SENSITIVE_RE.search(command):
        return False
    return Path(command.split()[0]).name in ALLOWED_COMMANDS


def resolve(path: str) -> Path | None:
    try:
        return Path(path).expanduser().resolve()
    except Exception:
        return None


def is_path_allowed(path: str) -> bool:
    target = resolve(path)
    if target is None:
        return False
    if SENSITIVE_RE.search(target.name) or any(
        SENSITIVE_RE.search(part) for part in target.parts
    ):
        return False
    for base in ALLOWED_BASE_PATHS:
        try:
            base_resolved = base.resolve()
        except Exception:
            continue
        if target == base_resolved or base_resolved in target.parents:
            return True
    return False


def is_write_allowed(path: str) -> bool:
    """Readable paths minus the bot's own source tree and .env."""
    if not is_path_allowed(path):
        return False
    target = resolve(path)  # is_path_allowed already proved this resolves
    for protected in PROTECTED_FOR_WRITING:
        protected = protected.resolve()
        if target == protected or protected in target.parents:
            return False
    return True
