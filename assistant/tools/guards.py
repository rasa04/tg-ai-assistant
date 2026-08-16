"""Safety checks shared by the tools.

This layer does not sandbox the host - it makes dangerous actions visible and
puts a human in front of them. Anything not provably read-only is routed
through a confirmation prompt rather than blocked outright.
"""
import glob
import os
import re
import shlex
from pathlib import Path

from ..config import PROJECT_ROOT, settings
from .registry import ToolContext

# Read-only diagnostics that may run without asking. Anything that can write,
# install, deploy or execute arbitrary code is deliberately absent: it still
# works, it just needs the user to approve it first.
#
# ponytail: these are unconfined by path, so `cat /etc/hosts` runs while
# read_file on it is refused - ALLOWED_BASE_PATHS binds only the file tools.
# Deliberate: a diagnostics whitelist that cannot look outside ~/lab answers
# almost nothing useful about the host. SENSITIVE_RE is what carries the
# weight here. Run every path-shaped token through is_path_allowed if the two
# guards ever need to state the same boundary.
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
# would otherwise print a live credential into the chat. `$'` only counts at
# the start of a token: there it opens ANSI-C quoting, which spells any byte
# it likes (`$'\x2e\x65\x6e\x76'` is `.env`), while mid-token it is the
# ordinary end-of-line anchor in `grep 'foo$'`.
SHELL_CONTROL_RE = re.compile(r"""[;&|<>`\n]|\$[\w{(]|(?:^|\s)\$['"]""")

# Secrets the file tools refuse to touch, and which force confirmation when
# they show up in a shell command. Shell history is in here because it is where
# pasted tokens and `export`ed keys end up, and it sits outside every allowed
# root - so nothing else stops `cat ~/.zsh_history` from printing them.
SENSITIVE_RE = re.compile(
    r'(?:^|[\s/\\\'"=])\.(?:env|ssh|aws|gnupg|netrc|npmrc|pypirc|git-credentials)\b'
    r'|\bid_(?:rsa|ed25519|ecdsa)\b'
    r'|\b(?:zsh|bash|fish|sh)_history\b'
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

# The bot must not be able to rewrite anything of its own. The whole project
# root, not just the package and .env: `venv/` lives here too, and a new .pth
# dropped into site-packages is code the next start executes - while write_file
# only asks before *overwriting*, so creating one would never prompt.
PROTECTED_FOR_WRITING = PROJECT_ROOT

# The bot does not run Claude Code for anybody, owner included: driving the CLI
# from a bot is exactly the automated access the consumer terms forbid, and
# ~/.claude is where its state and transcripts live. `\bclaude\b` also catches
# `sh -c "claude …"`, which no per-token check can see into; the path check
# below catches the obfuscated spellings the regex misses
# (`cat ~/.cl?ude/sessions/*.json`).
CLAUDE_HOME = Path.home() / '.claude'
CLAUDE_RE = re.compile(r'\bclaude\b', re.I)


def is_owner(ctx: ToolContext) -> bool:
    """True only for OWNER_CHAT_ID writing in its own private chat.

    is_admin() would not do: AUTHORIZED_USERS holds several accounts and a
    whole group inherits access from one member. The chat matters as much as
    the sender - the answer is delivered to the chat the request came from, so
    the owner asking in a group would publish it there. Read from `settings` at
    call time so an unset OWNER_CHAT_ID refuses everyone, id 0 included.
    """
    owner = settings.owner_id
    return bool(owner) and ctx.user_id == owner and ctx.chat_id == owner


def touches_claude(command: str) -> bool:
    """True when a shell command runs the claude CLI or reads ~/.claude.

    The refusal it drives is unconditional. Confirmation is no substitute: the
    card is shown to whoever asked, so they would simply approve themselves.
    """
    if CLAUDE_RE.search(command or ''):
        return True
    try:
        tokens = shlex.split(command or '')
    except ValueError:  # unbalanced quotes - fail closed
        return True
    expanded = [
        match for token in tokens for match in glob.glob(os.path.expanduser(token))
    ]
    home = CLAUDE_HOME.resolve()
    for token in tokens + expanded:
        target = resolve(token)
        if target is not None and (target == home or home in target.parents):
            return True
    return False


def is_command_allowed(command: str) -> bool:
    """True only for a bare read-only command with no shell control operators.

    The checks run on what the shell will see, not on what the model wrote:
    `create_subprocess_shell` removes quotes and expands globs, so `cat .en?`
    and `cat .e""nv` both reach .env while a regex over the raw string sees
    neither.
    """
    command = (command or '').strip()
    if not command or SHELL_CONTROL_RE.search(command):
        return False
    if SENSITIVE_RE.search(command):
        return False

    try:
        # Never [] for a non-empty string: shlex either yields tokens or raises.
        tokens = shlex.split(command)
    except ValueError:  # unbalanced quotes - let a human look at it
        return False

    expanded = [
        match for token in tokens for match in glob.glob(os.path.expanduser(token))
    ]
    if any(SENSITIVE_RE.search(part) for part in tokens + expanded):
        return False

    return Path(tokens[0]).name in ALLOWED_COMMANDS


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
    """Readable paths minus the bot's own tree - source, .env and venv alike."""
    if not is_path_allowed(path):
        return False
    target = resolve(path)  # is_path_allowed already proved this resolves
    protected = PROTECTED_FOR_WRITING.resolve()
    return target != protected and protected not in target.parents
